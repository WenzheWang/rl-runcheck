"""Inspect one snapshot of launcher-published updates on CPU."""

from pathlib import Path
import re

from .contracts import ContractError
from .launcher_update import inspect_update


_UPDATE_DIRECTORY = re.compile(r"update-([0-9]{8,})")


def inspect_capture(capture_dir: Path, job_id: str) -> dict:
    """Report complete and in-flight local receipts without reading Slurm."""
    if not isinstance(job_id, str) or not job_id.isdecimal():
        raise ContractError("job_id: expected decimal whole-job ID")
    if capture_dir.is_symlink() or not capture_dir.is_dir():
        raise ContractError("capture_dir: expected real directory")

    directories = {}
    for directory in capture_dir.iterdir():
        match = _UPDATE_DIRECTORY.fullmatch(directory.name)
        if match is None:
            continue
        step = int(match[1])
        if directory.name != f"update-{step:08d}":
            raise ContractError("update directory: expected canonical step name")
        directories[step] = directory

    counts = dict.fromkeys(("aligned", "mismatch", "pending", "invalid"), 0)
    updates = []
    previous_worker = None
    for step, directory in sorted(directories.items()):
        try:
            evidence, previous_worker = inspect_update(directory, job_id, expected_step=step,
                                                       previous_worker=previous_worker)
        except (OSError, ValueError) as exc:
            previous_worker = None
            reason = str(exc).replace(f"{directory}/", "")
            row = {"status": "invalid", "first_boundary": "evidence", "reason": reason}
        else:
            status = {"verified": "aligned", "unverified": "mismatch", "incomplete": "pending"}[evidence["status"]]
            row = {"status": status, "first_boundary": evidence["first_boundary"],
                   "bundle_sha256": evidence["bundle_sha256"],
                   "observed_trajectories": len(evidence.get("trajectories", []))}
            for name in ("diagnosis", "prior_worker", "missing"):
                if name in evidence:
                    row[name] = evidence[name]
            if evidence.get("request_coverage_error"):
                row.update(status="invalid", reason="request_coverage_error")
        updates.append({"step": step, **row})
        counts[row["status"]] += 1
    return {"schema": "launcher-capture-inspection/v1", "job_id": job_id, "accounting": "deferred",
            "counts": counts, "updates": updates}
