"""Inspect one snapshot of launcher-published updates on CPU."""

from pathlib import Path
import re

from .contracts import ContractError
from .launcher_update import inspect_update, read_plan


_UPDATE_DIRECTORY = re.compile(r"update-([0-9]{8,})")


def has_numbered_updates(path: Path) -> bool:
    return any(_UPDATE_DIRECTORY.fullmatch(entry.name) for entry in path.iterdir())


def has_launcher_layout(path: Path) -> bool:
    """Recognize canonical-layout markers, even if their entries are invalid."""
    if path.is_symlink() or not path.is_dir():
        return False
    child = path / "update-capture"
    return child.exists() or child.is_symlink() or has_numbered_updates(path)


def discover_capture(path: Path, job_id: str | None = None,
                     step: int | None = None) -> tuple[Path, str, int]:
    """Select one local update using only a shallow, single capture layout."""
    if path.is_symlink() or not path.is_dir():
        raise ContractError("capture path: expected real directory")
    if job_id is not None and (not isinstance(job_id, str) or not job_id.isdecimal()):
        raise ContractError("job_id: expected decimal whole-job ID")
    if step is not None and (type(step) is not int or step < 0):
        raise ContractError("step: expected nonnegative integer")

    child = path / "update-capture"
    if child.is_symlink():
        raise ContractError("update-capture: symlink is not accepted")
    roots = [path]
    if child.exists():
        if not child.is_dir():
            raise ContractError("update-capture: expected real directory")
        roots.append(child)
    layouts = []
    for root in roots:
        updates = {}
        for entry in root.iterdir():
            match = _UPDATE_DIRECTORY.fullmatch(entry.name)
            if match is None:
                continue
            if entry.name != f"update-{int(match[1]):08d}":
                raise ContractError("update directory: expected canonical step name")
            if entry.is_symlink() or not entry.is_dir():
                raise ContractError("update directory: expected real directory")
            updates[int(match[1])] = entry
        if updates:
            layouts.append((root, updates))
    if len(layouts) > 1:
        raise ContractError("capture path: both direct and update-capture layouts contain updates")
    if not layouts:
        raise ContractError("capture path: no canonical update directories found")
    root, updates = layouts[0]
    plans = {}
    for update_step, directory in sorted(updates.items()):
        plan_path = directory / "plan.json"
        if plan_path.is_symlink():
            raise ContractError(f"step {update_step}: plan.json symlink is not accepted")
        if not plan_path.exists():
            continue
        if not plan_path.is_file():
            raise ContractError(f"step {update_step}: plan.json must be a regular file")
        try:
            plan = read_plan(directory, None, update_step)
        except (OSError, ValueError) as exc:
            raise ContractError(f"step {update_step}: malformed or unreadable plan.json; check capture provenance") from exc
        if plan is not None:
            plans[update_step] = plan["job_id"]
    ids = set(plans.values())
    if len(ids) > 1 or (job_id is not None and ids and ids != {job_id}):
        raise ContractError("capture path: conflicting job IDs in plans; use a single-job capture")
    step_was_explicit = step is not None
    if step is None:
        if len(updates) != 1:
            candidates = ", ".join(str(value) for value in sorted(updates))
            raise ContractError(f"capture path: multiple update steps ({candidates}); provide --step")
        step = next(iter(updates))
    elif step not in updates:
        candidates = ", ".join(str(value) for value in sorted(updates))
        raise ContractError(f"capture path: step {step} not found; candidate steps: {candidates}")
    if step not in plans and (job_id is None or not step_was_explicit):
        raise ContractError(f"step {step}: no readable plan.json; provide --job-id and --step for a pending update")
    selected_job = job_id if job_id is not None else plans[step]
    return root, selected_job, step


def inspect_capture(
    capture_dir: Path,
    job_id: str,
    *,
    selected_step: int | None = None,
    strict_names: bool = False,
) -> dict:
    """Inspect all updates or one selected update with its adjacent prior readback."""
    if not isinstance(job_id, str) or not job_id.isdecimal():
        raise ContractError("job_id: expected decimal whole-job ID")
    if capture_dir.is_symlink() or not capture_dir.is_dir():
        raise ContractError("capture_dir: expected real directory")
    if selected_step is not None and (type(selected_step) is not int or selected_step < 0):
        raise ContractError("selected_step: expected nonnegative integer")

    directories = {}
    for directory in capture_dir.iterdir():
        match = _UPDATE_DIRECTORY.fullmatch(directory.name)
        if match is None:
            if strict_names and directory.name.startswith("update-"):
                raise ContractError("update directory: expected canonical step name")
            continue
        step = int(match[1])
        if directory.name != f"update-{step:08d}":
            raise ContractError("update directory: expected canonical step name")
        if selected_step is None or step == selected_step or step + 1 == selected_step:
            directories[step] = directory

    counts = dict.fromkeys(("aligned", "mismatch", "pending", "invalid"), 0)
    updates = []
    previous_worker = None
    for step, directory in sorted(directories.items()):
        if selected_step is not None and step != selected_step:
            continue
        prior_dir = directories.get(step - 1) if selected_step is not None else None
        try:
            evidence, previous_worker = inspect_update(directory, job_id, expected_step=step,
                                                       previous_worker=previous_worker, previous_update_dir=prior_dir)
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
