"""Read-only replay of one FlowGRPO LoRA B publication and later captured rollout."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re

from .contracts import ContractError, parse_json


_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_EVENTS = {"optimizer_before", "optimizer_after", "publisher_b",
           "receiver_b", "adapter_installed", "used_active_b"}


def _need(value, kind, where):
    if kind == "int":
        good = type(value) is int and value >= 0
    elif kind == "positive":
        good = type(value) in (int, float) and math.isfinite(value) and value > 0
    elif kind == "bool":
        good = type(value) is bool
    elif kind == "text":
        good = isinstance(value, str) and bool(value)
    elif kind == "digest":
        good = isinstance(value, str) and _DIGEST.fullmatch(value) is not None
    elif kind == "shape":
        good = (isinstance(value, list) and len(value) == 2 and
                all(type(dim) is int and dim > 0 for dim in value))
    else:
        raise AssertionError(kind)
    if not good:
        raise ContractError(f"{where}: expected {kind}")


def _field(row, key, kind, where):
    if key not in row:
        raise ContractError(f"{where}: missing {key}")
    _need(row[key], kind, f"{where}.{key}")
    return row[key]


def _one(rows, event, *, absent_ok=False):
    found = [row for row in rows if row["event"] == event]
    if len(found) > 1 or (not absent_ok and not found):
        raise ContractError(f"expected one {event}; observed {len(found)}")
    return found[0] if found else None


def _report(sources, status, last, stage=None, kind=None, detail="", action="none", *, job_state="completed"):
    return {
        "schema_version": 1,
        "adapter": "diffusion_lora_step",
        "source_sha256": sources,
        "run_id": None,
        "job_state": job_state,
        "check_status": status,
        "last_verified_stage": last,
        "observed_boundary": None if stage is None else {"stage": stage, "kind": kind},
        "root_cause": None,
        "next_action": {"kind": action, "detail": detail},
    }


def diffusion_step_evidence(run_dir: Path) -> dict:
    """Check one step-1 transaction in an existing ``exit-code``/``trace`` run.

    Digest comparison checks the producer-reported PEFT scaling expectation;
    the digest alone cannot independently recompute scaling.
    """
    run_dir = Path(run_dir)
    exit_bytes = (run_dir / "exit-code").read_bytes()
    exit_text = exit_bytes.decode("utf-8").strip()
    if not re.fullmatch(r"[0-9]+", exit_text):
        raise ContractError("exit-code: expected a nonnegative integer")
    exit_code = int(exit_text)
    trace_dir = run_dir / "trace"
    files = sorted(trace_dir.glob("pid-*.jsonl"))
    if not files:
        raise ContractError("trace: no pid-*.jsonl files")
    sources = {"exit-code": hashlib.sha256(exit_bytes).hexdigest(), "trace": {}}
    records = []
    for file in files:
        data = file.read_bytes()
        sources["trace"][file.name] = hashlib.sha256(data).hexdigest()
        for lineno, line in enumerate(data.decode("utf-8").splitlines(), 1):
            if not line.strip():
                raise ContractError(f"{file.name}:{lineno}: empty JSONL record")
            where = f"{file.name}:{lineno}"
            row = parse_json(line, where)
            event = _field(row, "event", "text", where)
            _field(row, "time_ns", "int", where)
            pid = _field(row, "pid", "int", where)
            if file.name != f"pid-{pid}.jsonl":
                raise ContractError(f"{where}: PID does not match filename")
            if event in _EVENTS:
                records.append(row)
    records.sort(key=lambda row: row["time_ns"])
    if exit_code != 0:
        return _report(sources, "blocked", None, "job_exit", "failed_check",
                       f"FlowGRPO job exited {exit_code}; inspect existing outputs.",
                       "inspect_existing_outputs", job_state="failed")

    publications = [r for r in records if r["event"] == "publisher_b"]
    published_transfers = {_field(r, "transfer", "text", "publisher_b") for r in publications}
    if len(published_transfers) != len(publications):
        raise ContractError("publisher_b: duplicate transfer identity")
    for row in records:
        if row["event"] in {"receiver_b", "adapter_installed", "used_active_b"}:
            transfer = _field(row, "transfer", "text", row["event"])
            if transfer not in published_transfers:
                raise ContractError(f"{row['event']}: transfer has no publication")

    pubs = [r for r in records if r["event"] == "publisher_b" and
            _field(r, "global_step", "int", "publisher_b") == 1]
    if len(pubs) != 1:
        raise ContractError(f"expected one step-1 publisher_b; observed {len(pubs)}")
    pub = pubs[0]
    for key, kind in (("transfer", "text"), ("name", "text"), ("sha256", "digest"),
                      ("expected_runtime_sha256", "digest"), ("shape", "shape"),
                      ("source_dtype", "text"), ("finite", "bool"),
                      ("cuda_ipc", "bool"), ("rank", "int"), ("alpha", "positive"),
                      ("nonzero", "int")):
        _field(pub, key, kind, "publisher_b")
    if pub["rank"] != 8 or pub["source_dtype"] != "torch.bfloat16" or pub["alpha"] != 16.0:
        return _report(sources, "unsupported", None, detail="Supported replay is BF16 LoRA rank 8, alpha 16, unmerged TP=1.", action="use_original_workflow")
    previous = [r for r in records if r["pid"] == pub["pid"] and r["time_ns"] < pub["time_ns"]]
    before = _one(previous, "optimizer_before")
    after = _one(previous, "optimizer_after")
    for label, row in (("optimizer_before", before), ("optimizer_after", after)):
        for key, kind in (("name", "text"), ("sha256", "digest"), ("shape", "shape"),
                          ("source_dtype", "text"), ("finite", "bool"),
                          ("grad_norm", "positive"), ("nonzero", "int")):
            _field(row, key, kind, label)
        for key, kind in (("global_step", "int"), ("transfer", "text")):
            if key in row and _field(row, key, kind, label) != pub[key]:
                raise ContractError(f"{label}.{key} does not match step-1 publication")
    optimizer_name = after["name"].removesuffix(".lora_B.default.weight")
    published_name = pub["name"].removeprefix("transformer.").removesuffix(".lora_B.weight")
    if (
        before["name"] != after["name"]
        or not after["name"].endswith(".lora_B.default.weight")
        or not pub["name"].endswith(".lora_B.weight")
        or not optimizer_name
        or optimizer_name != published_name
        or before["shape"] != after["shape"]
        or after["shape"] != pub["shape"]
        or pub["shape"][1] != pub["rank"]
    ):
        raise ContractError("optimizer and publication B sample shape/name do not pair")
    if not (before["time_ns"] < after["time_ns"] < pub["time_ns"]):
        raise ContractError("optimizer observations are not ordered before publication")
    if (not before["finite"] or not after["finite"] or
            before["source_dtype"] != "torch.bfloat16" or after["source_dtype"] != "torch.bfloat16" or
            before["sha256"] == after["sha256"] or after["nonzero"] == 0):
        return _report(sources, "blocked", None, "optimizer_update", "failed_check",
                       "No finite changed BF16 LoRA B sample after optimizer step.", "repair_boundary")
    if not pub["finite"] or not pub["cuda_ipc"] or pub["nonzero"] == 0:
        return _report(sources, "blocked", "optimizer_update", "publisher_payload", "failed_check",
                       "Publication did not report a finite nonzero BF16 CUDA IPC B payload.", "repair_boundary")
    if after["sha256"] != pub["sha256"]:
        return _report(sources, "blocked", "optimizer_update", "publisher_payload", "failed_check",
                       "Published raw B digest differs from the optimizer output.", "repair_boundary")

    transaction = [r for r in records if r.get("transfer") == pub["transfer"]]
    last = "publisher_payload"
    for event, stage in (("receiver_b", "ipc_receiver"),
                         ("adapter_installed", "adapter_install"),
                         ("used_active_b", "rollout_consumption")):
        row = _one(transaction, event, absent_ok=True)
        if row is None:
            return _report(sources, "awaiting_evidence", last, stage, "missing_evidence",
                           f"No {event} for the step-1 transfer.", "collect_stage_evidence")
        if event == "receiver_b":
            for key, kind in (("name", "text"), ("sha256", "digest"), ("shape", "shape"),
                              ("source_dtype", "text"), ("finite", "bool"),
                              ("cuda_ipc", "bool"), ("nonzero", "int")):
                _field(row, key, kind, event)
            good = (row["pid"] != pub["pid"] and row["time_ns"] > pub["time_ns"] and
                    row["cuda_ipc"] and row["finite"] and row["nonzero"] > 0 and
                    row["sha256"] == pub["sha256"] and row["shape"] == pub["shape"] and
                    row["name"] == pub["name"] and row["source_dtype"] == pub["source_dtype"])
        elif event == "adapter_installed":
            for key, kind in (("rank", "int"), ("alpha", "positive"),
                              ("adapter_id", "int"), ("stage_id", "int")):
                _field(row, key, kind, event)
            good = (row["pid"] == recv["pid"] and row["time_ns"] > recv["time_ns"] and
                    row["rank"] == pub["rank"] and row["alpha"] == pub["alpha"] and
                    row["adapter_id"] > 0)
        else:
            for key, kind in (("rank", "int"), ("alpha", "positive"),
                              ("adapter_id", "int"), ("stage_id", "int"),
                              ("sha256", "digest"), ("shape", "shape"),
                              ("source_dtype", "text"), ("finite", "bool"),
                              ("nonzero", "int"), ("device", "text")):
                _field(row, key, kind, event)
            request_ids = row.get("request_ids")
            if not isinstance(request_ids, list) or not request_ids or not all(isinstance(x, str) and x for x in request_ids):
                raise ContractError("used_active_b.request_ids: expected nonempty string list")
            good = (row["pid"] == recv["pid"] and row["time_ns"] > installed["time_ns"] and
                    row["rank"] == installed["rank"] and row["alpha"] == installed["alpha"] and
                    row["adapter_id"] == installed["adapter_id"] and row["stage_id"] == installed["stage_id"] and
                    row["shape"] == pub["shape"] and row["source_dtype"] == pub["source_dtype"] and
                    row["finite"] and row["nonzero"] > 0 and row["device"].startswith("cuda:") and
                    row["sha256"] == pub["expected_runtime_sha256"])
        if not good:
            detail = ("Consumed B did not match the producer-reported PEFT scaled digest and installed adapter metadata."
                      if event == "used_active_b" else f"{event} does not match the preceding step-1 link.")
            return _report(sources, "blocked", last, stage, "failed_check", detail, "repair_boundary")
        if event == "receiver_b":
            recv = row
        elif event == "adapter_installed":
            installed = row
        last = stage
    return _report(sources, "worker_observed", last, detail=(
        "One BF16 rank-8 alpha-16 transfer and later GPU request matched the reported scaled B digest; "
        "Optimizer step identity, TP=1 and PEFT scaling require source evidence where the trace does not record them."))
