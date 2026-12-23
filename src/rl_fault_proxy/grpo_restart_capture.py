"""Inspect native GRPO launcher and restart receipts in one saved job directory."""

import hashlib
from pathlib import Path
import re

from .contracts import ContractError, canonical_hash, load_json_with_sha256
from . import grpo_worker_restart as restart
from .launcher_inspection import has_numbered_updates


_MARKERS = tuple(
    f"{name}-{replica}.json"
    for name in ("restart-release", "restart-held", "restart-late", "gate-0-healthy-verified",
                 "gate-0-pre-restart", "gate-0-late-checked", "gate-0-fresh-verified")
    for replica in restart.REPLICAS
)
_JOB_DIRECTORY = re.compile(r"job-([0-9]+)")


def layout_present(path: Path) -> bool:
    if path.is_symlink() or not path.is_dir():
        return False
    root = path if path.name == "update-capture" else path / "update-capture"
    return not root.is_symlink() and any(
        (root / name).exists() or (root / name).is_symlink() for name in _MARKERS
    )


def discover_job_receipt(path: Path) -> Path | None:
    run = path.parent if path.name == "update-capture" else path
    receipt = run / restart.JOB_RECEIPT
    return receipt if receipt.exists() or receipt.is_symlink() else None


_DRIVER_LOG = {"bootstrap": "node-0.log", "placement": "placement.log", "config": "driver.log",
               "train": "train.log", "first-loss-sealed": "train.log", "first-loss-before-seal": "train.log", "verify": "driver.log",
               "complete": "driver.log"}
_EXIT_FIELDS = {"job_id", "head_srun", "worker_srun", "exit_code"}


def _read_launcher_record(path: Path, sources: dict) -> str:
    if path.is_symlink() or not path.is_file():
        raise ContractError(f"{path.name}: expected regular file")
    with path.open("rb") as stream:
        raw = stream.read(1025)
    if len(raw) > 1024 or not raw.isascii():
        raise ContractError(f"{path.name}: expected a short ASCII launcher record")
    sources[path.name] = hashlib.sha256(raw).hexdigest()
    return raw.decode("ascii")


def _read_launcher_exit(path: Path, sources: dict) -> tuple[str, int]:
    rows = [line.split("\t") for line in _read_launcher_record(path, sources).splitlines()]
    if any(len(row) != 2 for row in rows) or len(rows) != len(_EXIT_FIELDS):
        raise ContractError("exit.tsv: expected the four launcher fields")
    values = dict(rows)
    if values.keys() != _EXIT_FIELDS or not re.fullmatch(r"[0-9]+", values["job_id"]):
        raise ContractError("exit.tsv: invalid launcher fields or job ID")
    for field in ("head_srun", "worker_srun", "exit_code"):
        value = values[field]
        if field != "exit_code" and value == "not-started":
            continue
        if not re.fullmatch(r"[0-9]{1,3}", value) or int(value) > 255:
            raise ContractError(f"exit.tsv: invalid {field}")
    return values["job_id"], int(values["exit_code"])


def launcher_before_publication(path: Path, job_id: str | None, step: int | None) -> dict | None:
    """Read launcher records when there is no update or native publication marker."""
    run = path.parent if path.name == "update-capture" else path
    if run.is_symlink() or not run.is_dir():
        return None
    identity = _JOB_DIRECTORY.fullmatch(run.resolve().name)
    phase_path = run / "driver-phase"
    capture = run / "update-capture"
    if identity is None:
        return None
    if not (phase_path.exists() or phase_path.is_symlink()):
        return None
    if path == capture and not path.is_dir():
        return None
    if capture.is_symlink() or (capture.exists() and not capture.is_dir()):
        return None  # The generic capture reader rejects invalid layouts.
    if has_numbered_updates(run) or (capture.is_dir() and has_numbered_updates(capture)):
        return None
    if job_id is not None and re.fullmatch(r"[0-9]+", job_id) is None:
        raise ContractError("restart capture: expected decimal job ID")
    if step is not None and step != 0:
        raise ContractError("restart capture: only update step 0 is supported")

    sources = {}
    phase = _read_launcher_record(phase_path, sources).strip()
    if phase not in _DRIVER_LOG:
        raise ContractError("driver-phase: unrecognized launcher phase")
    terminal = run / "exit.tsv"
    exit_job, exit_code = None, None
    if terminal.exists() or terminal.is_symlink():
        exit_job, exit_code = _read_launcher_exit(terminal, sources)
    return {"job_id": identity[1], "phase": phase, "log": _DRIVER_LOG[phase], "exit_code": exit_code,
            "scope_conflict": any(item is not None and item != identity[1] for item in (exit_job, job_id)),
            "sources": sources}


def inspect(path: Path, job_id: str | None, step: int | None) -> dict:
    root = path if path.name == "update-capture" else path / "update-capture"
    if path.is_symlink() or not path.is_dir() or root.is_symlink() or not root.is_dir():
        raise ContractError("restart capture: expected regular job and update-capture directories")
    if job_id is not None and re.fullmatch(r"[0-9]+", job_id) is None:
        raise ContractError("restart capture: expected decimal job ID")
    if step is not None and step != 0:
        raise ContractError("restart capture: only update step 0 is supported")
    sources, missing, rows, available = {}, [], {}, {}

    def read(name):
        file = root / f"{name}.json"
        if file.is_symlink() or (file.exists() and not file.is_file()):
            raise ContractError(f"{name}: expected regular file")
        if not file.exists():
            missing.append(f"{name}.json")
            return None
        row, digest = load_json_with_sha256(file)
        if not isinstance(row, dict):
            raise ContractError(f"{name}: expected object")
        sources[f"{name}.json"] = digest
        return row

    for file_name in _MARKERS:
        file = root / file_name
        if file.exists() or file.is_symlink():
            available[file.stem] = read(file.stem)

    def expected(name):
        if name not in available:
            missing.append(f"{name}.json")
        return available.get(name)

    for replica in restart.REPLICAS:
        rows[f"release-{replica}"] = expected(f"restart-release-{replica}")
    releases = [rows[f"release-{r}"] for r in restart.REPLICAS]
    known = [row for row in releases if row is not None]
    identities = set()
    for name, row in available.items():
        scope = row.get("scope") if name.startswith(("restart-held-", "restart-late-")) else row
        receipt_job = scope.get("job_id") if isinstance(scope, dict) else None
        if not isinstance(receipt_job, str) or not re.fullmatch(r"[0-9]+", receipt_job):
            raise ContractError(f"{name}.json: expected decimal job ID")
        identities.add(receipt_job)
    directory = path.parent if path == root else path
    identity = _JOB_DIRECTORY.fullmatch(directory.resolve().name)
    if identity is not None:
        identities.add(identity[1])
    if job_id is not None:
        identities.add(job_id)
    if len(identities) > 1:
        return _report(sources, job_id or (identity[1] if identity else None),
                       "blocked", "scope_conflict", missing, ["mixed job identities"], None)
    selected_job = next(iter(identities), job_id)
    recorded_arms = [row.get("arm") for row in known]
    if any(arm not in ("healthy", "late") for arm in recorded_arms) or len(set(recorded_arms)) > 1:
        return _report(sources, selected_job, "blocked", "scope_conflict", missing, ["mixed or unknown arms"], None, releases)
    arm = recorded_arms[0] if recorded_arms else None
    if arm is None:
        return _report(sources, selected_job, "awaiting_evidence", "release", missing, [], None, releases)
    for replica in restart.REPLICAS:
        prefix = "gate-0-healthy-verified" if arm == "healthy" else "gate-0-fresh-verified"
        rows[f"marker-{replica}"] = expected(f"{prefix}-{replica}")
        if arm == "late":
            for stage in ("pre-restart", "late-checked"):
                rows[f"{stage}-{replica}"] = expected(f"gate-0-{stage}-{replica}")
            for stage in ("held", "late"):
                rows[f"{stage}-{replica}"] = expected(f"restart-{stage}-{replica}")

    conflicts = []
    scope = None
    for replica, gate in enumerate(releases):
        if gate is None:
            continue
        restart._object(gate, restart.GATE_FIELDS | {"released_ns"}, "restart release")
        if gate.get("released_ns") is None:
            missing.append(f"release-{replica}: release time")
        elif restart._count(gate["released_ns"], "release time") == 0:
            conflicts.append(f"release-{replica}: invalid release time")
        if gate.get("replica") != replica or gate.get("step") != 0 or gate.get("job_id") != selected_job:
            conflicts.append(f"release-{replica}: job, replica or step mismatch")
        current = tuple(gate.get(key) for key in ("job_id", "step", "update_id", "parameter", "full_bf16_digest"))
        if scope is None:
            scope = current
        elif scope != current:
            conflicts.append(f"release-{replica}: publication scope mismatch")
        marker = rows.get(f"marker-{replica}")
        if marker is not None and any(marker.get(key) != gate.get(key) for key in restart.SCOPE_FIELDS + ("full_bf16_digest",)):
            conflicts.append(f"marker-{replica}: scope mismatch")
        for stage in (("pre-restart", "late-checked", "held", "late") if arm == "late" else ()):
            row = rows.get(f"{stage}-{replica}")
            if row is None:
                continue
            observed = row.get("scope") if stage in ("held", "late") else row
            if not isinstance(observed, dict) or any(observed.get(key) != gate.get(key) for key in restart.SCOPE_FIELDS + ("full_bf16_digest",)):
                conflicts.append(f"{stage}-{replica}: scope mismatch")
        workers = gate.get("verified_workers")
        if not isinstance(workers, dict):
            missing.append(f"release-{replica}: verified_workers")
        else:
            for rank in restart.REPLICAS:
                worker = workers.get(str(rank))
                if not isinstance(worker, dict):
                    missing.append(f"release-{replica}: TP rank {rank} readback")
                else:
                    checks = restart._rank_checks(worker, gate, rank)
                    if False in checks:
                        conflicts.append(f"release-{replica}: TP rank {rank} readback mismatch")
                    elif None in checks:
                        missing.append(f"release-{replica}: TP rank {rank} readback fields")
    if len(known) == 2:
        checks = restart._gate_checks({r: releases[r] for r in restart.REPLICAS}, selected_job, arm)
        if False in checks:
            conflicts.append("replica publication or rank readbacks disagree")
        elif None in checks:
            missing.append("replica publication or rank readbacks incomplete")
    historical = None
    if arm == "late" and releases[1] is not None:
        target = releases[1].get("restart")
        if not isinstance(target, dict):
            missing.append("release-1: restart readbacks and verdict")
        else:
            checks = restart._late_checks(target, releases[1])
            fresh = target.get("after")
            released = releases[1].get("verified_workers")
            if not fresh or not released:
                checks.append(None)
            else:
                for rank in restart.RANK_KEYS:
                    left, right = fresh.get(rank) or {}, released.get(rank) or {}
                    checks.extend((
                        restart._same(restart._worker(left), restart._worker(right)),
                        restart._same(left.get("digest"), right.get("digest")),
                    ))
            if False in checks:
                conflicts.append("replica 1: late rejection or fresh release readbacks disagree")
            elif None in checks:
                missing.append("release-1: late receipt readback or verdict fields")
            elif rows["late-checked-1"] is not None and not conflicts:
                historical = {
                    "replica": 1,
                    "update_id": releases[1]["update_id"],
                    "late_accepted_ranks": target["late_accepted_ranks"],
                    "late_missing_ranks": target["late_verdict"]["missing_ranks"],
                    "injected_tp_rank": target["injected_readback"]["tp_rank"],
                    "next_action": "Read both current TP ranks for replica 1 before reopening the gate.",
                }
    if arm == "late" and len(known) == 2:
        for stage in ("held", "late"):
            probes = [{"replica": r, **rows[f"{stage}-{r}"]} for r in restart.REPLICAS if rows.get(f"{stage}-{r}")]
            checks, _ = restart._hold_checks(probes, {r: releases[r] for r in restart.REPLICAS})
            if False in checks:
                conflicts.append(f"{stage}: hold or native counters disagree")
            elif None in checks:
                missing.append(f"{stage}: hold evidence incomplete")
    if conflicts:
        return _report(sources, selected_job, "blocked", "scope_or_evidence_conflict", missing, conflicts, None, releases)
    if missing:
        return _report(sources, selected_job, "awaiting_evidence", "missing_evidence", missing, [], historical, releases)
    return _report(sources, selected_job, "worker_observed", "verified_release", [], [], historical,
                   releases=releases)


def _report(sources, job, status, stage, missing, conflicts, historical, releases=None):
    action = ("inspect_failed_check" if status == "blocked" else
              "collect_stage_evidence" if status == "awaiting_evidence" else "none")
    detail = ("Inspect conflicting publication scope, TP readbacks, and stale rejection." if conflicts else
              "Collect the named native restart receipts and both TP rank readbacks." if missing else
              "Current readbacks verify the release after the recorded rejection." if historical else
              "The current TP readbacks agree on the released publication.")
    replicas = []
    for replica, gate in enumerate(releases or []):
        if gate:
            workers = gate.get("verified_workers")
            ranks = sorted(int(rank) for rank in restart.RANK_KEYS if isinstance(workers, dict) and workers.get(rank))
            replicas.append({"replica": replica, "update_id": gate.get("update_id"), "tp_ranks": ranks})
    scope_digest = _release_identity(releases) if status == "worker_observed" else None
    return {"schema_version": 1, "adapter": "grpo_restart_capture", "source_sha256": sources,
            "run_id": job, "job_state": "unknown", "check_status": status,
            "last_verified_stage": "publication_release" if status == "worker_observed" else None,
            "observed_boundary": None if status == "worker_observed" else {"stage": stage, "kind": "failed_check" if conflicts else "missing_evidence"},
            "root_cause": None, "next_action": {"kind": action, "detail": detail},
            "capture_missing": sorted(set(missing)), "capture_conflicts": conflicts,
            "grpo_restart_capture": {"step": 0, "arm": next((gate.get("arm") for gate in releases or [] if gate), None),
                                     "replicas": replicas,
                                     "historical_stale_rejection": historical,
                                     "release_scope_sha256": scope_digest,
                                     "native_release_sha256": canonical_hash(releases) if scope_digest else None,
                                     "scope": "publication and restart readbacks only"}}


def _release_identity(gates):
    return canonical_hash([{key: value for key, value in gate.items() if key != "released_ns"}
                           for gate in gates])


def _first_batch(arm, job, scope_digest, *, native=False, step_bound=False, unsealed=False, stream_issues=()):
    if arm is None:
        return {"status": "missing_evidence", "detail": "Collect the first-batch receipt for this arm."}
    if not isinstance(arm, dict) or arm.get("job_id") != job:
        raise ContractError("first-batch receipt belongs to another parent")
    fields = restart.GATE_FIELDS | {"released_ns"} if native else restart.GATE_FIELDS
    gates = restart._indexed(arm.get("gates"), fields, "archived release gates")
    if gates.keys() != set(restart.REPLICAS):
        return {"status": "missing_evidence", "detail": "Collect both archived publication release gates."}
    digest = canonical_hash if native else _release_identity
    if digest([gates[replica] for replica in restart.REPLICAS]) != scope_digest:
        raise ContractError("archived release gates differ from this directory's update or worker readbacks")
    coverage = {}
    partial_loss = False
    if native and (step_bound or arm["first_batch_loss_rows"] is not None):
        rows = restart._batch_rows(arm, "first_batch_loss_rows", {"trajectory", "tokens", "rank"}) or []
        observed = {row["rank"] for row in rows if type(row.get("rank")) is int and row["rank"] in range(4)}
        coverage = {"observed_loss_ranks": sorted(observed), "missing_loss_ranks": sorted(set(range(4)) - observed)}
        partial_loss = step_bound and (unsealed or bool(coverage["missing_loss_ranks"]))
    checks, measured, _ = restart._loss_checks(arm, partial_loss=partial_loss, incomplete_stream=bool(stream_issues))
    missing = coverage.get("missing_loss_ranks", [])
    if missing:
        checks.append(None)
    if unsealed:
        checks.append(None)
        coverage["first_loss_unsealed"] = True
        coverage["observed_loss_rows_by_rank"] = {
            str(rank): sum(row.get("rank") == rank for row in rows) for rank in sorted(observed)
        }
    if partial_loss and measured is not None:
        coverage["observed_matching_trajectories"] = measured["matched_exactly_once"]
    mismatched = sorted({
        row["replica"]
        for row in (arm.get("first_requests") or []) + (arm.get("first_batch_replies") or [])
        if isinstance(row, dict) and type(row.get("replica")) is int and row["replica"] in restart.REPLICAS
        and type(row.get("policy")) is int and row["policy"] != 0
    })
    if mismatched:
        checks.append(False)
        coverage["policy_mismatch_replicas"] = mismatched
    if stream_issues:
        coverage["native_event_issues"] = stream_issues
        checks.extend(False if issue["kind"] == "invalid_line" else None for issue in stream_issues)
    missing_detail = f" Collect actual loss on actor ranks {', '.join(map(str, missing))}." if missing else ""
    if False in checks:
        detail = ("Check the first reply policy against the released publication." if mismatched else
                  "Inspect the invalid native event records listed in the report." if any(
                      issue["kind"] == "invalid_line" for issue in stream_issues) else
                  "Compare first replies and actual loss inputs for repeat or mismatched consumption.")
        return {"status": "failed_check", "detail": detail + missing_detail, **coverage}
    if None in checks:
        detail = ("The first actor loss was not sealed. Inspect the launcher exit and preserve the observed loss rows."
                  if unsealed and not missing else missing_detail.strip() or
                  "Collect both first replies and their actual actor loss rows.")
        return {"status": "missing_evidence", "detail": detail, **coverage}
    return {"status": "verified_exactly_once", **measured}


def join_run_evidence(result, receipt_path):
    """Join independent observations without using a bill as release or loss evidence."""
    capture = result.get("grpo_restart_capture", {})
    history = capture.get("historical_stale_rejection")
    boundary = result["observed_boundary"]
    first = ({"stage": "late_worker_rejection", "kind": "failed_check", **history} if history is not None else
             boundary if boundary and boundary["kind"] == "failed_check" else None)
    startup = result.get("grpo_startup_capture")
    failed_start = bool(startup and startup["launcher_exit_code"])
    released = result["check_status"] == "worker_observed"
    release = "verified" if released else "not_reached" if failed_start else "unverified"
    job = result["run_id"]
    batch = {"status": "not_reached" if failed_start else "unverified_release"}
    bill = {"job_id": job, "status": "deferred", "card_seconds": None, "card_hours": None,
            "detail": "Provide a settled restart receipt for this Slurm parent."}
    scheduler_failure = []
    if released:
        batch = {"status": "not_provided", "detail": "Provide the matching restart receipt to check actual loss inputs."}
    if receipt_path is not None:
        receipt = None
        try:
            if receipt_path.is_symlink() or not receipt_path.is_file():
                raise ContractError("restart receipt: expected a regular file")
            receipt, digest = load_json_with_sha256(receipt_path)
            result["source_sha256"]["restart_receipt"] = digest
            if isinstance(receipt, dict) and receipt.get("schema") == restart.JOB_SCHEMA:
                restart.job_receipt_header(receipt, job)
            else:
                restart._receipt_header(receipt)
        except (OSError, ValueError) as exc:
            bill.update(status="unverified", detail=str(exc))
            if released:
                batch = {"status": "invalid_receipt", "detail": str(exc)}
            receipt = None
        if receipt is not None:
            arm_name = "healthy" if capture.get("arm") == "healthy" else "recovery"
            scope_conflict = boundary and boundary["stage"] == "scope_conflict"
            if not scope_conflict:
                try:
                    bill = restart.parent_bill(receipt.get("accounting"), job)
                    if bill["status"] == "verified" and receipt.get("first_loss_unsealed") is True:
                        component_ids = {f"{job}+0", f"{job}+1"}
                        scheduler_failure = [
                            {key: row[key] for key in ("job_id", "state", "exit_code")}
                            for row in receipt["accounting"]["rows"]
                            if row["job_id"] in component_ids and row["state"] != "COMPLETED"
                        ]
                except ValueError as exc:
                    bill.update(status="unverified", detail=str(exc))
            else:
                bill.update(status="unverified", detail="Resolve the conflicting job identities first.")
            if released:
                try:
                    native = receipt["schema"] == restart.JOB_SCHEMA
                    arm = receipt.get("arm" if native else arm_name)
                    scope_key = "native_release_sha256" if native else "release_scope_sha256"
                    batch = _first_batch(arm, job, capture[scope_key], native=native,
                                         step_bound=receipt.get("first_actor_step") == 1,
                                         unsealed=native and receipt.get("first_loss_unsealed") is True,
                                         stream_issues=receipt.get("native_event_issues", ()) if native else ())
                    if receipt.get("first_actor_step") is not None:
                        batch["actor_step"] = receipt["first_actor_step"]
                except ValueError as exc:
                    batch = {"status": "invalid_receipt", "detail": str(exc)}
    if batch["status"] in ("failed_check", "missing_evidence", "invalid_receipt"):
        invalid = batch["status"] == "invalid_receipt"
        failed = batch["status"] != "missing_evidence"
        boundary = {"stage": "restart_receipt_binding" if invalid else "first_batch_actual_loss",
                    "kind": "failed_check" if failed else "missing_evidence"}
        result["observed_boundary"] = boundary
        result["check_status"] = "blocked" if failed else "awaiting_evidence"
        result["next_action"] = {"kind": "inspect_failed_check" if failed else "collect_stage_evidence",
                                 "detail": batch["detail"]}
        if failed and not invalid and first is None:
            first = boundary
    result["grpo_run_evidence"] = {"first_abnormal": first, "publication_release": release,
                                   "first_batch_actual_loss": batch, "slurm_parent": bill}
    if scheduler_failure:
        result["grpo_run_evidence"]["scheduler_termination"] = scheduler_failure
    return result


def observe_launcher_exit(path, result):
    """Keep a post-publication launcher failure separate from verified loss and release."""
    run = path.parent if path.name == "update-capture" else path
    terminal = run / "exit.tsv"
    if not (terminal.exists() or terminal.is_symlink()):
        summary = result["grpo_run_evidence"]
        if summary.get("scheduler_termination"):
            boundary = {"stage": "scheduler_termination", "kind": "failed_check"}
            if summary["first_abnormal"] is None:
                summary["first_abnormal"] = boundary
            result["check_status"] = "blocked"
            if result["observed_boundary"] is None or result["observed_boundary"]["kind"] == "missing_evidence":
                result.update(observed_boundary=boundary,
                              next_action={"kind": "inspect_failed_check",
                                           "detail": "Inspect the failed Slurm components and the retained loss snapshot."})
        return result
    sources = result["source_sha256"]
    job, code = _read_launcher_exit(terminal, sources)
    if job != result["run_id"]:
        raise ContractError("launcher exit receipt belongs to a different job")
    if code == 0:
        return result
    phase_path = run / "driver-phase"
    phase = None
    if phase_path.exists() or phase_path.is_symlink():
        phase = _read_launcher_record(phase_path, sources).strip()
        if phase not in _DRIVER_LOG:
            raise ContractError("driver-phase: unrecognized launcher phase")
    log = _DRIVER_LOG.get(phase, "driver.log")
    summary = result["grpo_run_evidence"]
    stage = ("launcher_after_publication" if summary["publication_release"] == "verified"
             else "launcher_with_unverified_publication")
    boundary = {"stage": stage, "kind": "failed_check"}
    summary["launcher_exit"] = {"job_id": job, "code": code, "phase": phase, "log": log}
    if summary["first_abnormal"] is None:
        summary["first_abnormal"] = boundary
    result["check_status"] = "blocked"
    if result["observed_boundary"] is None:
        result.update(observed_boundary=boundary,
                      next_action={"kind": "inspect_failed_check",
                                   "detail": f"Inspect {log} for the nonzero launcher exit."})
    return result
