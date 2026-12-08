"""Read-only diagnostic output shared by launch and rollout worker checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .contracts import ContractError, nonempty, object_keys, parse_json
from .forward_candidate import ProfileSource, decide
from .launch_trace import audit_canary


_JOB_STATES = {"running", "completed", "failed", "cancelled", "timeout", "unknown"}
_UNFINISHED = {"failed", "cancelled", "timeout"}


def _read(path: Path) -> tuple[dict, str]:
    data = path.read_bytes()
    return parse_json(data, str(path)), hashlib.sha256(data).hexdigest()


def _result(adapter, sources, status, action, detail, *, run_id=None,
            job_state="unknown", last_verified_stage=None, boundary=None):
    return {
        "schema_version": 1,
        "adapter": adapter,
        "source_sha256": sources,
        "run_id": run_id,
        "job_state": job_state,
        "check_status": status,
        "last_verified_stage": last_verified_stage,
        "observed_boundary": boundary,
        "root_cause": None,
        "next_action": {"kind": action, "detail": detail},
    }


def launch_evidence(spec_path: Path, trace_path: Path, job_path: Path | None = None) -> dict:
    spec, spec_sha = _read(spec_path)
    trace, trace_sha = _read(trace_path)
    report = audit_canary(spec, trace)
    sources = {"spec": spec_sha, "trace": trace_sha}
    job_state = "unknown"
    if job_path is not None:
        job, sources["job"] = _read(job_path)
        object_keys(job, {"run_id", "config_sha256", "trace_sha256", "state"}, set(), "job")
        if (job["run_id"], job["config_sha256"], job["trace_sha256"]) != (
                spec["run_id"], spec["config_sha256"], trace_sha):
            raise ContractError("job state belongs to a different run, configuration, or trace")
        nonempty(job["state"], "job.state")
        if job["state"] not in _JOB_STATES:
            raise ContractError("unrecognized job state")
        job_state = job["state"]

    status = report["status"]
    last = report["completed"][-1] if report["completed"] else None
    next_stage = report["next_stage"]
    boundary = None
    if status == "blocked":
        boundary = {"stage": next_stage, "kind": "failed_check"}
        action, detail = "inspect_failed_check", report["reason"]
    elif next_stage is not None:
        boundary = {"stage": next_stage, "kind": "missing_evidence"}
        action = "collect_stage_evidence"
        detail = f"Read existing observations for {next_stage}; capture entry and exit if evidence is absent."
    elif job_state in _UNFINISHED:
        action, detail = ("inspect_existing_outputs",
                          "The canary completed before the job ended unsuccessfully. "
                          "Check the stored outputs and final verification before retrying.")
    else:
        action, detail = "continue", report["reason"]
    return _result("launch_canary", sources, status, action, detail,
                   run_id=spec["run_id"], job_state=job_state,
                   last_verified_stage=last, boundary=boundary)


def worker_evidence(receipt_path: Path, *, profile: ProfileSource = None) -> dict:
    receipt, digest = _read(receipt_path)
    report = decide(receipt, digest, profile=profile)
    action = report["next_action"]
    boundary = None
    last_verified = None
    if action == "repair_boundary":
        finding = report["evidence"]["first_boundary"]
        status = "blocked"
        boundary = {"stage": finding["boundary"], "kind": "failed_check", "path": finding["path"]}
    elif action == "request_matched_replay":
        status = "blocked"
        last_verified = "worker_readback"
        boundary = {"stage": "token_logprob", "kind": "failed_check"}
    elif action == "none":
        status = "worker_observed"
        last_verified = "token_logprob"
    elif action == "use_original_workflow":
        status = "unsupported"
    else:
        status = "awaiting_evidence"
    sources = {"receipt": digest}
    if "profile_sha256" in report["evidence"]:
        sources["profile"] = report["evidence"]["profile_sha256"]
    return _result("rollout_worker", sources, status, action, report["reason"],
                   last_verified_stage=last_verified, boundary=boundary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="adapter", required=True)
    launch = commands.add_parser("launch", help="check a launch specification and trace")
    launch.add_argument("spec", type=Path)
    launch.add_argument("trace", type=Path)
    launch.add_argument("--job", type=Path, help="optional run-bound job state JSON")
    worker = commands.add_parser("worker", help="check a registered stock worker receipt")
    worker.add_argument("receipt", type=Path)
    worker.add_argument("--profile", type=Path, help="explicit trusted admission profile JSON")
    args = parser.parse_args()
    try:
        output = (launch_evidence(args.spec, args.trace, args.job) if args.adapter == "launch"
                  else worker_evidence(args.receipt, profile=args.profile))
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
