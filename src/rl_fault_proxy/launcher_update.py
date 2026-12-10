"""Audit one launcher-collected update bundle without executing its contents.

The fixed filenames are the collector's declared stage order. They do not by
themselves prove wall-clock ordering or that the collector was trustworthy.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re

from .allocation_cost import allocation_cost
from .contracts import ContractError, canonical_hash, load_json, load_json_with_sha256, nonempty, object_keys
from .vllm_weight_check import audit as audit_weights


_RANK = "dp0:pp0:pcp0:tp0"
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_NUMBERED = re.compile(r"(?:request|trajectory)-[0-9]+\.json\Z")


def _file(directory: Path, name: str) -> Path | None:
    path = directory / name
    if path.is_symlink():
        raise ContractError(f"{name}: symlink is not accepted")
    if not path.exists():
        return None
    if not path.is_file():
        raise ContractError(f"{name}: expected regular file")
    return path


def _text(row: dict, keys: tuple[str, ...], where: str) -> None:
    for key in keys:
        nonempty(row[key], f"{where}.{key}")


def _bound(row: dict, plan: dict, keys: tuple[str, ...], where: str) -> None:
    for key in keys:
        if row[key] != plan[key]:
            raise ContractError(f"{where}.{key}: does not match plan")


def _digest(value: object, where: str) -> None:
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise ContractError(f"{where}: expected lowercase SHA-256")


def _tokens(value: object, where: str) -> int:
    if not isinstance(value, list) or not value or any(type(x) is not int or x < 0 for x in value):
        raise ContractError(f"{where}: expected nonempty nonnegative integer list")
    return len(value)


def _allocation(sacct: Path, job_id: str, *, required_device_count: int | None = 1) -> dict:
    if sacct.is_symlink():
        return {"status": "unverified", "reason": "sacct_symlink"}
    if not sacct.is_file():
        return {"status": "missing", "reason": "sacct_missing"}
    try:
        raw = sacct.read_bytes()
        header, separator, body = raw.partition(b"\n")
        columns = header.split(b"|")
        if b"JobIDRaw" in columns and b"JobID" not in columns:
            columns[columns.index(b"JobIDRaw")] = b"JobID"
        receipt = allocation_cost(b"|".join(columns) + separator + body, [job_id])
    except (OSError, UnicodeError, ValueError) as exc:
        return {"status": "unverified", "reason": "invalid_parent_receipt", "detail": str(exc)}
    job = receipt["jobs"][0]
    if not job["terminal"]:
        status = "nonterminal"
    elif not job["complete"]:
        status = "unknown"
    elif job["failed"]:
        status = "failed"
    elif required_device_count is not None and job["device_count"] != required_device_count:
        status = "unverified"
    else:
        status = "verified"
    return {"status": status, "source_sha256": hashlib.sha256(raw).hexdigest(),
            "job_id": job_id, "state": job["state"], "issues": job["issues"],
            "device_count": job["device_count"], "elapsed_seconds": job["elapsed_seconds"],
            "device_seconds": job["device_seconds"]}


def _different(rows, left, right):
    return left in rows and right in rows and rows[left]["digest"] != rows[right]["digest"]


@dataclass(frozen=True)
class WorkerReadback:
    """Identity and digests from a complete, aligned update."""

    job_id: str
    worker_id: str
    parameter: str
    update_id: str
    step: int
    digest: str
    bundle_sha256: str

    def match_prior(self, plan: dict, digest: str) -> dict | None:
        if (self.job_id == plan["job_id"] and self.worker_id == plan["worker_id"]
                and self.parameter == plan["parameter"] and self.update_id != plan["update_id"]
                and self.step + 1 == plan["step"] and self.digest == digest):
            return {"step": self.step, "bundle_sha256": self.bundle_sha256}
        return None


def _prior_worker(previous_update_dir: Path, sacct: Path | None, job_id: str, step: int) -> WorkerReadback | None:
    """Verify the adjacent capture. A failed parent may still have a complete earlier readback."""
    try:
        receipt, readback = _audit_update(Path(previous_update_dir), sacct, job_id, expected_step=step)
    except (OSError, TypeError, ValueError, KeyError):
        return None
    failed_after_capture = (receipt["first_boundary"] == "allocation"
                            and receipt["allocation"]["status"] == "failed"
                            and receipt["allocation"]["device_count"] == 1)
    if receipt["status"] == "verified" or failed_after_capture:
        return readback
    return None


def audit(update_dir: Path, sacct: Path, job_id: str, *,
          previous_update_dir: Path | None = None) -> dict:
    """Check fixed files for one private update and its exact-parent sacct row.

    Missing files produce ``incomplete`` and the earliest absent stage. A
    present but malformed or foreign JSON file raises ``ContractError``.
    """
    result, _ = _audit_update(Path(update_dir), Path(sacct), job_id, previous_update_dir=previous_update_dir)
    return result


def inspect_update(update_dir: Path, job_id: str, *, expected_step: int,
                   previous_worker: WorkerReadback | None = None,
                   previous_update_dir: Path | None = None) -> tuple[dict, WorkerReadback | None]:
    """Check the receipt without requiring the Slurm parent to have finished."""
    return _audit_update(update_dir, None, job_id, expected_step=expected_step,
                         previous_worker=previous_worker, previous_update_dir=previous_update_dir)


def read_plan(update_dir: Path, job_id: str | None, expected_step: int | None) -> dict | None:
    """Validate launcher metadata before selecting or auditing an update."""
    plan_path = _file(update_dir, "plan.json")
    if plan_path is None:
        return None
    plan = load_json(plan_path)
    object_keys(plan, {"schema_version", "job_id", "step", "worker_id", "update_id",
                       "policy_version", "parameter", "requests"}, set(), "plan")
    if type(plan["schema_version"]) is not int or plan["schema_version"] != 1:
        raise ContractError("plan.schema_version: expected 1")
    _text(plan, ("job_id", "worker_id", "update_id", "policy_version", "parameter"), "plan")
    if job_id is not None and plan["job_id"] != job_id:
        raise ContractError("plan.job_id: does not match requested job")
    if job_id is None and not plan["job_id"].isdecimal():
        raise ContractError("plan.job_id: expected decimal whole-job ID")
    if type(plan["step"]) is not int or plan["step"] < 0:
        raise ContractError("plan.step: expected nonnegative integer")
    if expected_step is not None and plan["step"] != expected_step:
        raise ContractError("plan.step: does not match update directory")
    if type(plan["requests"]) is not int or not 1 <= plan["requests"] <= 8:
        raise ContractError("plan.requests: expected integer in 1..8")
    if ":" in plan["parameter"]:
        raise ContractError("plan.parameter: rank prefix is not accepted")
    return plan


def _audit_update(update_dir: Path, sacct: Path | None, job_id: str, *,
                  expected_step: int | None = None, previous_update_dir: Path | None = None,
                  previous_worker: WorkerReadback | None = None) -> tuple[dict, WorkerReadback | None]:
    if not isinstance(job_id, str) or not job_id.isdecimal():
        raise ContractError("job_id: expected decimal whole-job ID")
    if update_dir.is_symlink() or not update_dir.is_dir():
        raise ContractError("update_dir: expected real directory")
    allocation = _allocation(sacct, job_id) if sacct is not None else {"status": "deferred", "job_id": job_id}
    plan = read_plan(update_dir, job_id, expected_step)
    if plan is None:
        return {"status": "incomplete", "first_boundary": "plan", "missing": ["plan.json"],
                "allocation": allocation, "bundle_sha256": None}, None
    count = plan["requests"]
    names = ["actor.json", "wire.json", "transfer.json", "worker.json"]
    names += [f"request-{index}.json" for index in range(count)]
    names += [f"trajectory-{index}.json" for index in range(count)]
    expected = set(names)
    for entry in update_dir.iterdir():
        if _NUMBERED.fullmatch(entry.name) and entry.name not in expected:
            raise ContractError(f"unexpected numbered evidence file: {entry.name}")
    paths = {name: _file(update_dir, name) for name in names}
    missing = [name for name in names if paths[name] is None]
    coverage_path = _file(update_dir, "request-coverage-error.json")
    if coverage_path is not None:
        paths["request-coverage-error.json"] = coverage_path
    rows = {}
    file_sha256 = {}
    for name, path in paths.items():
        if path is not None:
            rows[name], file_sha256[name] = load_json_with_sha256(path)
    wire = rows.get("wire.json")
    if wire is not None:
        object_keys(wire, {"job_id", "update_id", "worker_id", "policy_version", "digest",
                           "nbytes", "dtype", "shape"}, set(), "wire")
        _bound(wire, plan, ("job_id", "update_id", "worker_id", "policy_version"), "wire")
        _digest(wire["digest"], "wire.digest")
        shape = wire["shape"]
        sizes = {"torch.bfloat16": 2, "torch.float32": 4}
        itemsize = sizes.get(wire["dtype"]) if isinstance(wire["dtype"], str) else None
        if (itemsize is None or not isinstance(shape, list) or not shape
                or any(type(dim) is not int or dim <= 0 for dim in shape)
                or type(wire["nbytes"]) is not int or wire["nbytes"] != math.prod(shape) * itemsize):
            raise ContractError("wire: invalid dtype, shape or byte count")
    key = f"{_RANK}:{plan['parameter']}"
    stages = {}
    for index, stage in enumerate(("actor", "transfer", "worker")):
        name = f"{stage}.json"
        if name not in rows:
            continue
        row = rows[name]
        object_keys(row, {"job_id", "update_id", "worker_id", "policy_version", "digest"}, set(), stage)
        _text(row, ("job_id", "update_id", "worker_id", "policy_version"), stage)
        _bound(row, plan, ("job_id", "update_id", "worker_id", "policy_version"), stage)
        _digest(row["digest"], f"{stage}.digest")
        stages[stage] = {"update_id": row["update_id"], "worker_id": row["worker_id"],
                         "policy_version": row["policy_version"], "sequence": index,
                         "checksums": {key: row["digest"]}}
    requests = []
    request_digests = []
    request_ids = set()
    for index in range(count):
        name = f"request-{index}.json"
        if name not in rows:
            continue
        row = rows[name]
        object_keys(row, {"job_id", "update_id", "worker_id", "policy_version",
                          "request_id", "weight_sha256"}, set(), name)
        _text(row, ("job_id", "update_id", "worker_id", "policy_version", "request_id"), name)
        _bound(row, plan, ("job_id", "update_id", "worker_id"), name)
        _digest(row["weight_sha256"], f"{name}.weight_sha256")
        if row["request_id"] in request_ids:
            raise ContractError(f"{name}.request_id: duplicate")
        request_ids.add(row["request_id"])
        requests.append({"update_id": row["update_id"], "worker_id": row["worker_id"],
                         "policy_version": row["policy_version"], "sequence": index + 3,
                         "request_id": row["request_id"]})
        request_digests.append((row["request_id"], row["weight_sha256"]))
    trajectories = []
    for index in range(count):
        name = f"trajectory-{index}.json"
        if name not in rows:
            continue
        row = rows[name]
        object_keys(row, {"job_id", "update_id", "request_id", "prompt_ids", "response_ids"}, set(), name)
        _text(row, ("job_id", "update_id", "request_id"), name)
        _bound(row, plan, ("job_id", "update_id"), name)
        request = rows.get(f"request-{index}.json")
        if request is not None and row["request_id"] != request["request_id"]:
            raise ContractError(f"{name}.request_id: does not match request-{index}.json")
        trajectories.append({"index": index, "request_id": row["request_id"],
                             "prompt_tokens": _tokens(row["prompt_ids"], f"{name}.prompt_ids"),
                             "response_tokens": _tokens(row["response_ids"], f"{name}.response_ids"),
                             "sha256": canonical_hash(row)})
    if coverage_path is not None:
        coverage = rows["request-coverage-error.json"]
        fields = ("job_id", "update_id", "worker_id", "policy_version")
        object_keys(coverage, set(fields) | {"reason"}, set(), "request-coverage-error")
        _bound(coverage, plan, fields, "request-coverage-error")
        nonempty(coverage["reason"], "request-coverage-error.reason")
    bundle_hash = canonical_hash({"plan": plan, "file_sha256": file_sha256})
    wire_mismatch = wire is not None and wire["dtype"] == "torch.bfloat16" and _different(rows, "wire.json", "transfer.json")
    stale = [request_id for request_id, digest in request_digests
             if "worker.json" in rows and digest != rows["worker.json"]["digest"]]
    if missing or coverage_path is not None:
        first = next(stage for stage, failed in (
            ("actor", "actor.json" in missing),
            ("transfer", "wire.json" in missing or "transfer.json" in missing or wire_mismatch
             or _different(rows, "actor.json", "transfer.json")),
            ("worker", "worker.json" in missing or _different(rows, "transfer.json", "worker.json")),
            ("requests", coverage_path is not None or len(requests) != count or stale
             or any(row["policy_version"] != plan["policy_version"] for row in requests)),
            ("trajectories", len(trajectories) != count),
        ) if failed)
        return {"status": "incomplete", "first_boundary": first, "missing": missing,
                "allocation": allocation, "bundle_sha256": bundle_hash,
                "trajectories": trajectories, "request_coverage_error": coverage_path is not None}, None
    spec = {"schema_version": 1, "worker_id": plan["worker_id"], "update_id": plan["update_id"],
            "policy_version": plan["policy_version"], "rank": _RANK,
            "parameters": [plan["parameter"]],
            "first_requests": [rows[f"request-{i}.json"]["request_id"] for i in range(count)]}
    normalized = {"schema_version": 1, "actor": stages["actor"], "transfer": stages["transfer"],
                  "worker": {"update_id": stages["worker"]["update_id"],
                             "worker_id": stages["worker"]["worker_id"],
                             "policy_version": stages["worker"]["policy_version"],
                             "sequence": 2, "response": {"checksums": stages["worker"]["checksums"]}},
                  "requests": requests}
    weight = audit_weights(spec, normalized)
    first = weight["first_boundary"]
    if wire_mismatch and first in (None, "worker", "requests"):
        first = "transfer"
    if first is None and stale:
        first = "requests"
    readback = None
    if first is None:
        readback = WorkerReadback(plan["job_id"], plan["worker_id"], plan["parameter"],
                                  plan["update_id"], plan["step"], rows["worker.json"]["digest"], bundle_hash)
    if first is None and sacct is not None and allocation["status"] != "verified":
        first = "allocation"
    diagnosis = None
    prior_worker = None
    if first is None:
        diagnosis = "aligned"
    elif first == "worker":
        diagnosis = "worker_weight_mismatch"
        if not stale:
            if previous_update_dir is not None:
                previous_worker = _prior_worker(previous_update_dir, sacct, job_id, plan["step"] - 1)
            if previous_worker is not None:
                prior_worker = previous_worker.match_prior(plan, rows["worker.json"]["digest"])
        if prior_worker is not None:
            diagnosis = "stale_worker_weight"
    elif first == "requests":
        diagnosis = "request_weight_drift" if stale else "policy_marker_mismatch"
    return {"status": "verified" if first is None else "unverified", "first_boundary": first,
            "diagnosis": diagnosis, "prior_worker": prior_worker,
            "allocation": allocation, "bundle_sha256": bundle_hash,
            "weight": {"status": weight["status"], "first_boundary": weight["first_boundary"],
                       "boundaries": weight["boundaries"], "spec_sha256": weight["spec_sha256"],
                       "evidence_sha256": weight["evidence_sha256"]},
            "request_weight_mismatches": stale, "trajectories": trajectories,
            "wire_matches_bf16_digest": None if wire["dtype"] != "torch.bfloat16" else not wire_mismatch,
            "stage_order_basis": "collector_declared_fixed_filenames"}, readback
