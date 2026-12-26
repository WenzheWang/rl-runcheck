"""Read-only diagnostic output shared by launch and rollout worker checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from .bf16_reload import CASES as BF16_RELOAD_CASES, inspect as inspect_bf16_reload
from .contracts import ContractError, canonical_hash, load_json_with_sha256, nonempty, object_keys, string_list
from .derived_state import audit as audit_derived_state
from .forward_candidate import ProfileSource, decide
from .launcher_inspection import discover_capture, has_launcher_layout, inspect_capture
from .launch_trace import audit_canary
from .diffusion_step import diffusion_step_evidence
from . import async_recovery, checkpoint_publication, late_recovery, nccl_publication, owned_abort
from . import ascend_replica_scale
from . import (
    grpo_apply_omission, grpo_launcher, grpo_loss_cohort, grpo_replica_gate, grpo_restart_capture, grpo_worker_restart,
)
from . import coordinator_recovery, native_update, publication_roster, rollout_admission_capture, vllm_mm_reload
from .receiver_admission import ARCHIVED_SHA256 as RECEIVER_ARCHIVE_SHA256
from .receiver_admission import CASES as RECEIVER_CASES, inspect as inspect_receiver
from .request_adapter import audit as audit_request_adapter
from .resumed_update import audit as audit_resumed_update, STAGES as RESUME_STAGES
from .resumed_update_pair import audit as audit_resumed_update_pair
from .adapter_stream import audit as audit_adapter_stream
from .vllm_weight_check import audit as audit_vllm_weight_update, validate_spec as validate_vllm_spec


_JOB_STATES = {"running", "completed", "failed", "cancelled", "timeout", "unknown"}
_UNFINISHED = {"failed", "cancelled", "timeout"}
_DIFFUSION_LEGACY = "verl-omni-diffusion-lora-a/v1"
_DIFFUSION_BOUND = "verl-omni-diffusion-lora-a/v2"
_DIFFUSION_MODE = "diffusion-unmerged-peft-tp1"
_DIFFUSION_SCOPE = "one BF16 LoRA-A slice in a dense, unmerged, TP=1 adapter"
_SAMPLE_FIELDS = {"update_id", "module", "shape", "row", "offset", "count"}
_TP2_ADMISSION_CASES = {
    "healthy": ("healthy", "healthy_allow"),
    "stale": ("faulty", "rank1_skipped"),
    "missing": ("faulty", "rank1_readback_missing"),
    "repaired": ("faulty", "repaired_allow"),
}
_ASYNC_RECOVERY_ADAPTERS = {
    async_recovery.SCHEMA: (async_recovery, "async_recovery",
                            "one resumed update on one data-parallel rank, with only planned recovery samples"),
    late_recovery.SCHEMA: (late_recovery, "late_recovery",
                           "two adjacent updates after one restore, observed on one data-parallel rank"),
    owned_abort.SCHEMA: (owned_abort, "owned_abort",
                         "one rollout request and its pause, abort, scheduler and recovery evidence"),
    owned_abort.ENGINE_SCHEMA: (owned_abort, "engine_abort",
                                "one rollout request from abort submission to the first request after engine resume"),
    grpo_launcher.SCHEMA: (grpo_launcher, "grpo_launcher",
                           "one Ascend 950DT running native synchronous GRPO with "
                           "Qwen3-0.6B BF16 TP1 and one sampled projection"),
    grpo_loss_cohort.SCHEMA: (grpo_loss_cohort, "grpo_loss_cohort",
                              "three fixed-input Ascend 950DT GRPO update-2 arms with "
                              "rank-0 sampled weight readbacks before request release"),
}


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
    spec, spec_sha = load_json_with_sha256(spec_path)
    trace, trace_sha = load_json_with_sha256(trace_path)
    report = audit_canary(spec, trace)
    sources = {"spec": spec_sha, "trace": trace_sha}
    job_state = "unknown"
    if job_path is not None:
        job, sources["job"] = load_json_with_sha256(job_path)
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
    receipt, digest = load_json_with_sha256(receipt_path)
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


def bf16_reload_evidence(receipt_path: Path, case: str) -> dict:
    receipt, digest = load_json_with_sha256(receipt_path)
    stage, kind, detail = inspect_bf16_reload(receipt, case)
    status, action = {
        "failed_check": ("blocked", "inspect_failed_check"),
        "missing_evidence": ("awaiting_evidence", "collect_stage_evidence"),
        None: ("worker_observed", "none"),
    }[kind]
    previous_stage = {
        "actor": None, "publication": "actor", "worker_readback": "publication",
        "token_logprob": "worker_readback", None: "worker_readback",
    }[stage]
    boundary = {"stage": stage, "kind": kind} if stage else None
    result = _result("bf16_reload", {"receipt": digest}, status, action, detail,
                     last_verified_stage=previous_stage, boundary=boundary)
    result["case"] = case
    result["evidence_mode"] = "archived_receipt"
    result["score_check_scope"] = "fixed_token_presence_and_finiteness"
    return result


def _integer(value, where, minimum=0):
    if type(value) is not int or value < minimum:
        raise ContractError(f"{where}: expected integer >= {minimum}")


def launcher_evidence(capture_dir: Path, job_id: str, step: int) -> dict:
    """Project the local inspection result for one exact update step."""
    _integer(step, "step")
    capture = inspect_capture(capture_dir, job_id, selected_step=step)
    update = next((row for row in capture["updates"] if row["step"] == step), {})
    return _launcher_result(capture, update, step)


def _launcher_result(capture: dict, update: dict, step: int) -> dict:
    status = update.get("status")
    bundle = update.get("bundle_sha256")
    sources = {} if bundle is None else {"bundle": bundle}
    stage = update.get("first_boundary")
    boundary = None
    if status == "aligned":
        check_status, action = "worker_observed", "none"
        detail = "The captured weight checks and request bindings passed for this update."
    elif status == "mismatch":
        check_status, action = "blocked", "inspect_failed_check"
        boundary = {"stage": stage, "kind": "failed_check"}
        detail = f"Inspect the captured evidence at the {stage} boundary for step {step}."
    elif status == "invalid":
        check_status, action = "blocked", "check_provenance"
        invalid_stage = "requests" if update.get("reason") == "request_coverage_error" else "evidence"
        boundary = {"stage": invalid_stage, "kind": "invalid_evidence"}
        detail = f"Check the capture's provenance, job and step binding, and request coverage for step {step}."
    else:
        check_status, action = "awaiting_evidence", "collect_stage_evidence"
        if status == "pending":
            # In a partial bundle, the first boundary may be an earlier observed difference.
            boundary = {"stage": stage, "kind": "incomplete_evidence"}
        detail = f"Collect the remaining launcher evidence for step {step}."

    result = _result("launcher_update", sources, check_status, action, detail,
                     run_id=capture["job_id"], boundary=boundary)
    result["observed_update"] = {
        "step": step, "diagnosis": update.get("diagnosis"), "accounting": capture["accounting"],
        "observed_trajectories": update.get("observed_trajectories"),
    }
    if update.get("prior_worker") is not None:
        result["observed_update"]["prior_worker"] = update["prior_worker"]
    return result


def _admission_capture_evidence(path: Path, job_id: str | None, step: int | None) -> dict:
    report = rollout_admission_capture.inspect(path, job_id, step)
    missing = report["missing"]
    recovery = report["capture"]["recovery"]
    boundary = None
    if report["pause_failed"]:
        boundary = {"stage": "pause", "kind": "failed_check"}
    elif recovery["pause_confirmed"] is False:
        boundary = {"stage": "pause", "kind": "failed_check"}
    elif recovery["pause_confirmed"] is True and (
            recovery["new_request_rejected"] is False or recovery["new_engine_entries"] not in (None, 0)):
        boundary = {"stage": "admission_after_pause", "kind": "failed_check"}
    if missing:
        status, action = "awaiting_evidence", "collect_stage_evidence"
        detail = "Collect the remaining rollout admission observations."
        if boundary is None:
            boundary = {"stage": "admission_evidence", "kind": "missing_evidence"}
    elif boundary is not None:
        status, action = "blocked", "inspect_failed_check"
        detail = f"Inspect the rollout {boundary['stage']} boundary at update {step}."
    else:
        status, action = "worker_observed", "none"
        detail = "The paired trainer and server observations confirm pause and the subsequent update."
    result = _result("rollout_admission_capture", report["sources"], status, action, detail,
                     run_id=job_id, boundary=boundary)
    result["admission_capture"] = report["capture"]
    if missing:
        result["capture_missing"] = missing
    return result


def _mm_reload_evidence(path: Path, job_id: str | None) -> dict:
    report = vllm_mm_reload.inspect(path, job_id)
    stage = report["failed_stage"]
    missing = report["missing"]
    summary = report["summary"]
    if stage is not None:
        status, action, kind = "blocked", "inspect_failed_check", "failed_check"
        if summary["first_request_error"] == "encoder_cache_miss":
            detail = ("Inspect scheduler and worker encoder-cache invalidation across reload. "
                      "Repeat the same image request with an explicit encoder-cache reset and compare the result.")
        elif stage == "first_request":
            detail = "Read the earliest native error for the first request after reload."
        else:
            detail = f"Inspect the native exception at {stage} before retrying the request."
    elif missing:
        status, action, kind = "awaiting_evidence", "collect_stage_evidence", "missing_evidence"
        stage = missing[0]
        detail = "Collect the missing phase observations from the same reload and repeated request."
    else:
        status, action, kind = "worker_observed", "none", None
        detail = "The repeated request returned after reload. The report describes the recorded API calls and response."
    result = _result("vllm_mm_reload", report["source_sha256"], status, action, detail,
                     run_id=report["run_id"], last_verified_stage=report["last_verified_stage"],
                     boundary={"stage": stage, "kind": kind} if kind else None)
    result["vllm_mm_reload"] = summary
    if missing:
        result["capture_missing"] = missing
    return result


def capture_evidence(path: Path, job_id: str | None = None, step: int | None = None,
                     *, restart_receipt: Path | None = None) -> dict:
    """Discover one captured update using a single saved directory layout."""
    if (path / vllm_mm_reload.FILENAME).exists():
        if step is not None or restart_receipt is not None:
            raise ContractError("multimodal reload capture is a single attempt without a GRPO step or restart receipt")
        if (has_launcher_layout(path) or grpo_restart_capture.layout_present(path)
                or rollout_admission_capture.layout_present(path)):
            raise ContractError("multiple capture layouts in the same directory")
        return _mm_reload_evidence(path, job_id)
    if grpo_restart_capture.layout_present(path):
        result = grpo_restart_capture.inspect(path, job_id, step)
        joined = grpo_restart_capture.join_run_evidence(
            result, restart_receipt or grpo_restart_capture.discover_job_receipt(path))
        return grpo_restart_capture.observe_launcher_exit(path, joined)
    if not has_launcher_layout(path) and rollout_admission_capture.layout_present(path):
        if restart_receipt is not None:
            raise ContractError("--restart-receipt requires a native GRPO launcher directory")
        return _admission_capture_evidence(path, job_id, step)
    startup = grpo_restart_capture.launcher_before_publication(path, job_id, step)
    if startup is not None:
        return grpo_restart_capture.join_run_evidence(
            _grpo_startup_evidence(startup), restart_receipt or grpo_restart_capture.discover_job_receipt(path))
    if restart_receipt is not None:
        raise ContractError("--restart-receipt requires a native GRPO launcher directory")
    capture_dir, selected_job, selected_step = discover_capture(path, job_id, step)
    capture = inspect_capture(capture_dir, selected_job, selected_step=selected_step)
    update = next((row for row in capture["updates"] if row["step"] == selected_step), {})
    result = _launcher_result(capture, update, selected_step)
    missing = update.get("missing", [])
    if missing:
        result["capture_missing"] = missing
        result["next_action"]["detail"] += " Missing files: " + ", ".join(missing) + "."
    return result


def _grpo_startup_evidence(startup: dict) -> dict:
    exit_code = startup["exit_code"]
    if startup["scope_conflict"]:
        status, stage = "blocked", "scope_conflict"
        action, detail = "inspect_failed_check", "Check that the launcher exit record and requested ID belong to this job."
        exit_code = None
    elif exit_code is None:
        status, stage = "awaiting_evidence", "launcher_exit_or_first_publication"
        action = "collect_stage_evidence"
        detail = "Check the scheduler and wait for a publication or collect the launcher exit record."
    elif exit_code != 0:
        status, stage = "blocked", "launcher_before_publication"
        action = "inspect_failed_check"
        detail = f"Inspect {startup['log']} at the recorded driver phase and reconcile the scheduler exit status."
    else:
        status, stage = "awaiting_evidence", "publication_release"
        action = "collect_stage_evidence"
        detail = "The launcher exited successfully. Collect the first publication receipts and both TP rank readbacks."
    result = _result("grpo_startup_capture", startup["sources"], status, action, detail,
                     run_id=startup["job_id"],
                     boundary={"stage": stage, "kind": "failed_check" if status == "blocked" else "missing_evidence"})
    result["grpo_startup_capture"] = {"driver_phase": startup["phase"], "launcher_exit_code": exit_code}
    return result


def vllm_weight_update_evidence(spec_path: Path, evidence_path: Path) -> dict:
    """Project one rank-local, sampled weight update audit into schema v1."""
    spec, spec_sha = load_json_with_sha256(spec_path)
    evidence, evidence_sha = load_json_with_sha256(evidence_path)
    return _project_vllm_weight_update(spec, evidence, {"spec": spec_sha, "evidence": evidence_sha})


def _project_vllm_weight_update(spec: dict, evidence: dict, sources: dict, *, rank_only: bool = False) -> dict:
    checked = audit_vllm_weight_update(spec, evidence, rank_only=rank_only)
    adapter = "vllm_weight_update"
    scope = ("selected parameter checksums on one vLLM rank" if rank_only else
             "selected parameter checksums and the first completed request batch on one vLLM rank")

    # A malformed or foreign capture must not become a diagnosis, even if an
    # earlier checksum differs. The audit validates the field shapes first.
    actor, transfer, worker = (evidence[name] for name in ("actor", "transfer", "worker"))
    for name, row in (("actor", actor), ("transfer", transfer), ("worker", worker)):
        if any(row[field] != spec[field] for field in ("update_id", "worker_id", "policy_version")):
            raise ContractError(f"{name}: foreign update, worker, or policy identity")
    if not actor["sequence"] < transfer["sequence"] < worker["sequence"]:
        raise ContractError("weight observations: invalid sequence order")
    requests = evidence["requests"]
    expected = set(spec["first_requests"])
    ids = [row["request_id"] for row in requests]
    if len(set(ids)) != len(ids) or any(row["update_id"] != spec["update_id"] for row in requests) or not set(ids) <= expected:
        raise ContractError("requests: duplicate or foreign request/update identity")
    sequences = [row["sequence"] for row in requests]
    if sequences != sorted(set(sequences)) or any(sequence <= worker["sequence"] for sequence in sequences):
        raise ContractError("requests: invalid execution observation order")

    last = None
    for stage in ("actor", "transfer", "worker"):
        row = checked["boundaries"][stage]
        if row.get("mismatches"):
            return _result(adapter, sources, "blocked", "inspect_failed_check",
                           f"Inspect the {stage} checksum boundary for {scope}.",
                           last_verified_stage=last,
                           boundary={"stage": stage, "kind": "failed_check"})
        if row["missing"]:
            return _result(adapter, sources, "awaiting_evidence", "collect_stage_evidence",
                           f"Collect the missing {stage} sampled checksums for {scope}.",
                           last_verified_stage=last,
                           boundary={"stage": stage, "kind": "missing_evidence"})
        last = stage

    if checked["boundaries"]["requests"]["wrong_policy_or_worker"]:
        return _result(adapter, sources, "blocked", "inspect_failed_check",
                       f"Inspect the execution-side policy version and worker binding for {scope}.",
                       last_verified_stage=last,
                       boundary={"stage": "requests", "kind": "failed_check"})
    if set(ids) != expected:
        return _result(adapter, sources, "awaiting_evidence", "collect_stage_evidence",
                       f"Collect the remaining first completed request observations for {scope}.",
                       last_verified_stage=last,
                       boundary={"stage": "requests", "kind": "missing_evidence"})
    return _result(adapter, sources, "worker_observed", "none",
                   f"The captured checks agree for {scope}.", last_verified_stage="worker" if rank_only else "requests")


def _check_engine_requests(spec: dict, evidence: dict) -> dict:
    expected = set(spec["first_requests"])
    requests = evidence["engine_requests"]
    if not isinstance(requests, list):
        raise ContractError("engine_requests: expected list of engine execution observations")
    previous_sequence = max((row["worker"]["sequence"] for row in evidence["ranks"].values()), default=-1)
    complete = set()
    seen = set()
    stale = False
    for index, request in enumerate(requests):
        where = f"engine_requests[{index}]"
        object_keys(request, {"update_id", "request_id", "sequence", "token_count", "weight_versions"},
                    set(), where)
        request_id = request["request_id"]
        nonempty(request_id, f"{where}.request_id")
        if request_id not in expected or request_id in seen or request["update_id"] != spec["update_id"]:
            raise ContractError(f"{where}: duplicate or foreign request/update identity")
        seen.add(request_id)
        sequence, token_count = request["sequence"], request["token_count"]
        _integer(sequence, f"{where}.sequence")
        if sequence <= previous_sequence:
            raise ContractError(f"{where}: invalid execution observation order")
        previous_sequence = sequence
        _integer(token_count, f"{where}.token_count", 1)
        spans = request["weight_versions"]
        if not isinstance(spans, list):
            raise ContractError(f"{where}.weight_versions: expected list of token spans")
        if not spans:
            continue
        offset = 0
        for span_index, span in enumerate(spans):
            span_where = f"{where}.weight_versions[{span_index}]"
            object_keys(span, {"start", "end", "version"}, set(), span_where)
            start, end, version = span["start"], span["end"], span["version"]
            _integer(start, f"{span_where}.start")
            _integer(end, f"{span_where}.end", 1)
            nonempty(version, f"{span_where}.version")
            if start != offset or end <= start or end > token_count:
                raise ContractError(f"{span_where}: expected contiguous token spans")
            offset = end
            stale = stale or version != spec["policy_version"]
        if offset != token_count:
            raise ContractError(f"{where}.weight_versions: expected coverage through token_count")
        complete.add(request_id)

    if stale:
        status, kind = "blocked", "failed_check"
    elif complete != expected:
        status, kind = "awaiting_evidence", "missing_evidence"
    else:
        status, kind = "worker_observed", None
    return {"check_status": status, "observed_boundary": {"stage": "requests", "kind": kind} if kind else None}


def vllm_weight_update_group_evidence(spec_path: Path, evidence_path: Path) -> dict:
    """Audit every declared rank and report coverage for one offline update."""
    spec, spec_sha = load_json_with_sha256(spec_path)
    evidence, evidence_sha = load_json_with_sha256(evidence_path)
    engine_scope = type(spec.get("schema_version")) is int and spec["schema_version"] == 2
    spec_fields = {"schema_version", "run_id", "update_id", "policy_version", "ranks"}
    evidence_fields = {"schema_version", "run_id", "update_id", "ranks"}
    if engine_scope:
        spec_fields.add("first_requests")
        evidence_fields.add("engine_requests")
    object_keys(spec, spec_fields, set(), "group spec")
    object_keys(evidence, evidence_fields, set(), "group evidence")
    version = 2 if engine_scope else 1
    if any(type(row["schema_version"]) is not int or row["schema_version"] != version for row in (spec, evidence)):
        raise ContractError(f"expected group schema_version {version}")
    if engine_scope:
        string_list(spec["first_requests"], "group spec.first_requests")
        if not spec["first_requests"]:
            raise ContractError("group spec.first_requests: expected nonempty request list")
    for field in ("run_id", "update_id", "policy_version"):
        nonempty(spec[field], f"group spec.{field}")
    for field in ("run_id", "update_id"):
        nonempty(evidence[field], f"group evidence.{field}")
        if evidence[field] != spec[field]:
            raise ContractError(f"group evidence: foreign {field}")
    if not isinstance(spec["ranks"], dict) or not spec["ranks"]:
        raise ContractError("group spec.ranks: expected nonempty rank map")
    if not isinstance(evidence["ranks"], dict):
        raise ContractError("group evidence.ranks: expected rank map")
    declared = sorted(spec["ranks"])
    observed = sorted(evidence["ranks"])
    unknown = set(observed) - set(declared)
    if unknown:
        raise ContractError(f"group evidence.ranks: unknown ranks {sorted(unknown)}")
    # Check every declaration, including those with no capture, before diagnosing any rank.
    for rank in declared:
        rank_spec = validate_vllm_spec(spec["ranks"][rank], rank_only=engine_scope)
        if rank_spec["rank"] != rank or any(rank_spec[field] != spec[field]
                                           for field in ("update_id", "policy_version")):
            raise ContractError(f"group spec.ranks.{rank}: foreign rank, update, or policy identity")
    rank_results = {}
    group_sources = {"group_spec": spec_sha, "group_evidence": evidence_sha}
    for rank in observed:
        rank_results[rank] = _project_vllm_weight_update(
            spec["ranks"][rank], evidence["ranks"][rank], group_sources, rank_only=engine_scope)
    engine_requests = _check_engine_requests(spec, evidence) if engine_scope else None
    request_boundary = engine_requests["observed_boundary"] if engine_requests is not None else None
    missing = sorted(set(declared) - set(observed))
    blocked = [rank for rank, row in rank_results.items() if row["check_status"] == "blocked"]
    awaiting = [rank for rank, row in rank_results.items() if row["check_status"] == "awaiting_evidence"]
    locations = {rank: f"{rank} ({rank_results[rank]['observed_boundary']['stage']})"
                 for rank in blocked + awaiting}
    boundary = None
    last = None
    if blocked:
        status, action = "blocked", "inspect_failed_check"
        detail = f"Inspect failed rank checks: {', '.join(locations[rank] for rank in blocked)}."
    elif request_boundary is not None and request_boundary["kind"] == "failed_check":
        status, action = "blocked", "inspect_failed_check"
        detail = "Inspect the execution-side policy versions observed by the vLLM engine."
        boundary = request_boundary
        last = "worker" if not (missing or awaiting) else None
    elif missing or awaiting:
        status, action = "awaiting_evidence", "collect_stage_evidence"
        needed = [locations.get(rank, f"{rank} (no receipt)") for rank in sorted(missing + awaiting)]
        detail = f"Collect missing or incomplete rank evidence: {', '.join(needed)}."
    elif request_boundary is not None:
        status, action = "awaiting_evidence", "collect_stage_evidence"
        detail = "Collect the remaining engine request observations and token version spans."
        boundary = request_boundary
        last = "worker"
    else:
        status, action = "worker_observed", "none"
        detail = "All declared rank checks passed for this update."
        if engine_scope:
            detail = "All declared rank checks and engine request checks passed for this update."
            last = "requests"
    result = _result("vllm_weight_update_group", {"spec": spec_sha, "evidence": evidence_sha},
                     status, action, detail, run_id=spec["run_id"], last_verified_stage=last, boundary=boundary)
    result.update({"update_id": spec["update_id"], "declared_ranks": declared,
                   "observed_ranks": observed, "missing_ranks": missing,
                   "rank_results": rank_results})
    if engine_scope:
        result.update({"request_scope": "engine", "engine_requests": engine_requests})
    return result


def derived_state_evidence(receipt_path: Path) -> dict:
    """Project a fixed-input component comparison into the diagnostic record."""
    receipt, receipt_sha = load_json_with_sha256(receipt_path)
    verified, stage, reason = audit_derived_state(receipt)
    target = receipt["target"]
    if reason is None:
        status, action, kind = "worker_observed", "none", None
        detail = "Source weight, derived buffer and fixed-input output match the scoped cold load."
    elif reason == "missing_evidence":
        status, action, kind = "awaiting_evidence", "collect_stage_evidence", "missing_evidence"
        detail = f"Collect both active and cold-reference digests for {stage}."
    else:
        status, action, kind = "blocked", "inspect_failed_check", "failed_check"
        detail = {
            "worker": "Check the source parameter loaded for this update before checking derived state.",
            "derived_state": "Check whether the update refreshed the derived buffer used by the kernel.",
            "fixed_input_output": "Trace the kernel on the same input and check its other execution state.",
        }[stage]
        if reason == "matches_previous_derived":
            detail = "The active derived bytes match the earlier update. Check the refresh hook for this component."
    result = _result("derived_state", {"receipt": receipt_sha}, status, action, detail,
                     run_id=target["run_id"], last_verified_stage=verified[-1] if verified else None,
                     boundary={"stage": stage, "kind": kind} if stage is not None else None)
    result.update(target=target, reason=reason,
                  observation_origins={name: receipt[name]["origin"]
                                       for name in ("cold_reference", "active", "previous")
                                       if name in receipt})
    return result


def _digest(value, where):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ContractError(f"{where}: expected lowercase SHA-256")


def _diffusion_sample(record, where):
    for key in ("update_id", "module"):
        nonempty(record[key], f"{where}.{key}")
    shape = record["shape"]
    if not isinstance(shape, list) or len(shape) != 2:
        raise ContractError(f"{where}.shape: expected a matrix shape")
    for dim in shape:
        _integer(dim, f"{where}.shape dimension", 1)
    row, offset, count = record["row"], record["offset"], record["count"]
    _integer(row, f"{where}.row")
    _integer(offset, f"{where}.offset")
    _integer(count, f"{where}.count", 1)
    if row >= shape[0] or offset + count > shape[1] or count > 64:
        raise ContractError(f"{where}: sample is out of bounds or exceeds 64 elements")


def diffusion_evidence(receipt_path: Path) -> dict:
    """Replay the sampled CUDA IPC and active-adapter checks of a diffusion receipt."""
    receipt, digest = load_json_with_sha256(receipt_path)
    sources = {"receipt": digest}
    adapter = "diffusion_lora_worker"
    for key in ("schema", "mode"):
        nonempty(receipt.get(key), f"receipt.{key}")
    if receipt["schema"] not in (_DIFFUSION_LEGACY, _DIFFUSION_BOUND) or receipt["mode"] != _DIFFUSION_MODE:
        return _result(adapter, sources, "unsupported", "use_original_workflow",
                       f"This adapter checks {_DIFFUSION_SCOPE}.")
    bound = receipt["schema"] == _DIFFUSION_BOUND
    mandatory = _SAMPLE_FIELDS | {"schema", "mode", "request_id", "stage_id", "adapter_id"}
    optional = {"actor", "publisher", "active_worker", "latent_sha256", "latent_shape"}
    if bound:
        mandatory |= {"transfer_id", "worker_instance"}
        optional.add("receiver")
    else:
        optional.add("ipc_receiver_sha256")
    object_keys(receipt, mandatory, optional, "receipt")
    _diffusion_sample(receipt, "receipt")
    nonempty(receipt["request_id"], "receipt.request_id")
    _integer(receipt["stage_id"], "receipt.stage_id")
    _integer(receipt["adapter_id"], "receipt.adapter_id", 1)
    if bound:
        nonempty(receipt["transfer_id"], "receipt.transfer_id")
        nonempty(receipt["worker_instance"], "receipt.worker_instance")

    sampled = {}
    roles = ("actor", "publisher", "receiver", "active_worker") if bound else ("actor", "publisher", "active_worker")
    for name in roles:
        observation = receipt.get(name)
        sampled[name] = None
        if observation is None:
            continue
        fields = _SAMPLE_FIELDS | {"dtype", "sha256", "adapter_id"}
        if bound:
            fields |= {"transfer_id", "stage_id"}
        if name == "active_worker":
            fields |= {"stage_id", "request_id", "worker_instance", "read_at"}
        if name == "receiver":
            fields |= {"worker_instance", "read_at"}
        object_keys(observation, fields, set(), name)
        _diffusion_sample(observation, name)
        if any(observation[key] != receipt[key] for key in _SAMPLE_FIELDS) or observation["dtype"] != "bfloat16":
            raise ContractError(f"{name}: sample coordinates or BF16 dtype do not match the receipt")
        _digest(observation["sha256"], f"{name}.sha256")
        if bound:
            _integer(observation["stage_id"], f"{name}.stage_id")
            if (observation["transfer_id"], observation["stage_id"]) != (receipt["transfer_id"], receipt["stage_id"]):
                raise ContractError(f"{name}: transfer or stage does not match the receipt")
            if name in ("receiver", "active_worker") and observation["worker_instance"] != receipt["worker_instance"]:
                raise ContractError(f"{name}: worker instance does not match the receipt")
        if name == "receiver" and observation["read_at"] != "ipc_bucket_callback":
            raise ContractError("receiver: incompatible capture position")
        if name == "active_worker":
            _integer(observation["stage_id"], f"{name}.stage_id")
            nonempty(observation["worker_instance"], f"{name}.worker_instance")
            if observation["adapter_id"] is not None:
                _integer(observation["adapter_id"], f"{name}.adapter_id", 1)
            if (observation["stage_id"], observation["request_id"], observation["read_at"]) != (
                    receipt["stage_id"], receipt["request_id"], "after_activation_before_forward"):
                raise ContractError("active_worker: incompatible stage, request or readback position")
        else:
            _integer(observation["adapter_id"], f"{name}.adapter_id", 1)
            if observation["adapter_id"] != receipt["adapter_id"]:
                raise ContractError(f"{name}: adapter ID does not match the receipt")
        sampled[name] = observation["sha256"]

    received = sampled["receiver"] if bound else receipt.get("ipc_receiver_sha256")
    if received is not None:
        _digest(received, "receipt.ipc_receiver_sha256")
    checks = (
        ("actor_expected", sampled["actor"], None, "/actor", ""),
        ("publisher_payload", sampled["publisher"], sampled["actor"], "/publisher/sha256",
         "Check which adapter snapshot the publisher selected."),
        ("ipc_receiver", received, sampled["publisher"], "/receiver/sha256" if bound else "/ipc_receiver_sha256",
         "Inspect the CUDA IPC transfer and the tensor lifetime in the receive callback."),
        ("active_adapter", None if receipt.get("active_worker") is None else receipt["active_worker"]["adapter_id"],
         receipt["adapter_id"], "/active_worker/adapter_id", "Inspect the request's active adapter selection."),
        ("worker_readback", sampled["active_worker"], received, "/active_worker/sha256",
         "Inspect the adapter slot binding and active GPU buffer."),
    )
    last = None
    for stage, observed, expected, path, detail in checks:
        absent = (receipt.get("active_worker") is None if stage == "active_adapter" else observed is None)
        if absent:
            return _result(adapter, sources, "awaiting_evidence", "collect_stage_evidence",
                           f"Capture {stage} for the same update and sample.", last_verified_stage=last,
                           boundary={"stage": stage, "kind": "missing_evidence", "path": path})
        if stage != "actor_expected" and observed != expected:
            if not bound:
                detail += " The legacy receipt does not record transfer identity for each observation."
            return _result(adapter, sources, "blocked", "repair_boundary", detail, last_verified_stage=last,
                           boundary={"stage": stage, "kind": "failed_check", "path": path})
        last = stage
    if not bound:
        return _result(adapter, sources, "sample_hashes_agree", "collect_stage_evidence",
                       f"Matching hashes for {_DIFFUSION_SCOPE}. Capture v2 to check transfer and worker identity.",
                       last_verified_stage=last)
    return _result(adapter, sources, "worker_observed", "none",
                   f"Matching captured transfer identities and bytes for {_DIFFUSION_SCOPE}.", last_verified_stage=last)


def request_adapter_evidence(receipt_path: Path) -> dict:
    receipt, receipt_sha = load_json_with_sha256(receipt_path)
    checks, executed = audit_request_adapter(receipt)
    last = None
    boundary = None
    for stage, kind in checks.items():
        if kind != "verified":
            boundary = {"stage": stage, "kind": kind}
            break
        last = stage
    if boundary is None:
        status, action = "worker_observed", "none"
        detail = ("Registration, request selection, scheduled artifact and active worker weights match the plan."
                  if receipt["schema"] == "rollout-request-adapter/v2" else
                  "Registration, request selection and initial worker prefill routing match the plan.")
    else:
        status, action = (("blocked", "inspect_failed_check") if boundary["kind"] == "failed_check"
                          else ("awaiting_evidence", "collect_stage_evidence"))
        detail = {
            "adapter_registration": "Check the engine's registered adapter IDs before the request.",
            "request_adapter": "Inspect the adapter ID on the scheduled request.",
            "request_artifact": "Inspect the independently captured scheduled request artifact digest.",
            "worker_adapter": "Inspect the worker's adapter slot routing for the initial prefill.",
            "worker_adapter_weights": "Inspect the active worker slot, scope and post-forward weight digest.",
        }[boundary["stage"]]
    result = _result("request_adapter", {"receipt": receipt_sha}, status, action, detail,
                     run_id=receipt["run_id"], last_verified_stage=last, boundary=boundary)
    observations = {}
    if "registration" in receipt:
        observations["registered_adapter_ids"] = receipt["registration"]["adapter_ids"]
    if "request" in receipt:
        observations["scheduled_adapter_id"] = receipt["request"]["adapter_id"]
    if executed is not None:
        observations["worker_prefill_adapter_ids"] = list(dict.fromkeys(executed))
        observations["observed_prefill_tokens"] = receipt["prefill_token_count"]
    if receipt["schema"] == "rollout-request-adapter/v2":
        if "request_artifact" in receipt:
            observations["request_artifact_sha256"] = receipt["request_artifact"]["sha256"]
        if "execution_weights" in receipt:
            observations["worker_weights_sha256"] = receipt["execution_weights"]["sha256"]
            observations["worker_weights_slot"] = receipt["execution_weights"]["slot"]
            observations["worker_weights_scope"] = receipt["execution_weights"]["scope"]
    result.update(request_id=receipt["request_id"], update_id=receipt["update_id"],
                  worker_rank=receipt["worker_rank"], expected_adapter_id=receipt["expected_adapter_id"],
                  stage_checks=checks, observations=observations)
    if receipt["schema"] == "rollout-request-adapter/v2":
        result["adapter_binding"] = receipt["adapter_binding"]
        if boundary is None:
            result["verified_adapter_version"] = receipt["adapter_binding"]["version"]
    return result


def adapter_stream_evidence(receipt_path: Path) -> dict:
    receipt, receipt_sha = load_json_with_sha256(receipt_path)
    checked = audit_adapter_stream(receipt)
    boundary = checked["boundary"]
    if boundary is None:
        status, action = "worker_observed", "none"
        detail = "All captured prefill and decode tokens match their expected adapter weights."
    elif boundary["kind"] == "failed_check":
        status, action = "blocked", "inspect_failed_check"
        detail = f"Inspect token {checked['first_unverified_token']} at the {boundary['stage']} boundary."
    else:
        status, action = "awaiting_evidence", "collect_stage_evidence"
        detail = f"Collect token {checked['first_unverified_token']} evidence at the {boundary['stage']} boundary."
    spec_sha = canonical_hash({key: value for key, value in receipt.items() if key != "tokens"})
    result = _result("request_adapter_stream", {"receipt": receipt_sha, "spec": spec_sha}, status, action, detail,
                     run_id=receipt["run_id"],
                     last_verified_stage=("token_coverage" if boundary is None else None),
                     boundary=boundary)
    result.update(scope=receipt["scope"], request_id=receipt["request_id"],
                  worker_rank=receipt["worker_rank"], checked_tokens=checked["checked_tokens"],
                  expected_token_count=checked["expected_token_count"],
                  first_unverified_token=checked["first_unverified_token"],
                  token_results=checked["token_results"])
    return result


def resumed_update_evidence(receipt_path: Path, case: str | None = None) -> dict:
    """Project a saved synchronous or asynchronous recovery receipt."""
    receipt, receipt_sha = load_json_with_sha256(receipt_path)
    schema = receipt.get("schema")
    if schema == grpo_loss_cohort.TP2_GATE_SCHEMA:
        return _tp2_admission_evidence(receipt, receipt_sha, case)
    if case is not None:
        raise ContractError("resume-update --case applies only to the archived Ascend GRPO TP2 receipt")
    if isinstance(schema, str) and schema in _ASYNC_RECOVERY_ADAPTERS:
        return _async_recovery_evidence(receipt, receipt_sha)
    paired = receipt.get("schema") == "resume-update-pair/v1"
    audit = audit_resumed_update_pair if paired else audit_resumed_update
    stage, kind, detail, summary = audit(receipt)
    status, action = {
        "failed_check": ("blocked", "inspect_failed_check"),
        "missing_evidence": ("awaiting_evidence", "collect_stage_evidence"),
        None: ("worker_observed", "none"),
    }[kind]
    last = RESUME_STAGES[RESUME_STAGES.index(stage) - 1] if stage and stage != RESUME_STAGES[0] else None
    if stage is None:
        last = RESUME_STAGES[-1]
    result = _result("resumed_update", {"receipt": receipt_sha}, status, action, detail,
                     run_id=receipt["run_id"], last_verified_stage=last,
                     boundary={"stage": stage, "kind": kind} if stage else None)
    result["scope"] = (
        "two DP ranks and one optimizer minibatch per arm, with matched rollout inputs"
        if paired else "one DP rank and one optimizer minibatch; opaque field aliases, no raw tensors"
    )
    result["resumed_update"] = summary
    return result


def _tp2_admission_evidence(receipt: dict, receipt_sha: str, case: str | None) -> dict:
    if not isinstance(case, str) or case not in _TP2_ADMISSION_CASES:
        raise ContractError("select --case healthy, stale, missing, or repaired for the paired Ascend GRPO TP2 receipt")
    cohort = grpo_loss_cohort.audit_tp2_gate(receipt)
    attempt, name = _TP2_ADMISSION_CASES[case]
    arm = receipt["arms"][attempt]
    gate = next(row for row in arm["stages"] if row["name"] == name)
    update = arm["capture"]["restored_update"]
    missing = sorted(int(rank) for rank in arm["expected"].keys() - gate["readbacks"].keys())
    stale = sorted(int(rank) for rank, digest in gate["readbacks"].items() if digest != arm["expected"][rank])
    kind = None
    if stale:
        status, action, kind = "blocked", "inspect_failed_check", "failed_check"
        detail = (f"Keep admission closed for update {update}. "
                  f"Reapply the weights on TP rank {stale[0]} and read back both ranks.")
    elif missing:
        status, action, kind = "awaiting_evidence", "collect_stage_evidence", "missing_evidence"
        detail = (f"Keep admission closed for update {update}. "
                  f"Collect the active shard digest from TP rank {missing[0]} for this publication.")
    else:
        status, action = "worker_observed", "none"
        detail = f"The recorded update {update} matches both TP ranks and the archived first request and loss cohort."
    result = _result("ascend_grpo_tp2_admission", {"receipt": receipt_sha}, status, action, detail,
                     last_verified_stage="first_request_and_loss" if kind is None else None,
                     boundary={"stage": "worker_readback", "kind": kind} if kind else None)
    result.update(case=case, evidence_mode="archived_receipt",
                  scope="one restored synchronous BF16 GRPO update and one sampled projection on two TP ranks",
                  tp2_admission={"update": update, "publication": gate["publication"], "admitted": gate["admitted"],
                                 "stale_ranks": stale, "missing_ranks": missing,
                                 "before_admission": {key: gate[key] for key in
                                                      ("engine_requests", "generated_tokens", "delivered_tokens")}})
    if gate["admitted"]:
        result["tp2_admission"]["loss_cohort"] = cohort
    return result


def _async_recovery_evidence(receipt: dict, receipt_sha: str) -> dict:
    auditor, adapter, scope = _ASYNC_RECOVERY_ADAPTERS[receipt["schema"]]
    stage, kind, detail, summary = auditor.audit(receipt)
    status, action = {
        "failed_check": ("blocked", "inspect_failed_check"),
        "missing_evidence": ("awaiting_evidence", "collect_stage_evidence"),
        None: ("worker_observed", "none"),
    }[kind]
    last = None
    for name, outcome in summary["stages"].items():
        if outcome["status"] != "verified":
            break
        last = name
    result = _result(adapter, {"receipt": receipt_sha}, status, action, detail,
                     run_id=receipt["run_id"], last_verified_stage=last,
                     boundary={"stage": stage, "kind": kind} if stage else None)
    result["scope"] = scope
    result[adapter] = summary
    return result


def receiver_admission_evidence(receipt_path: Path, case: str) -> dict:
    receipt, digest = load_json_with_sha256(receipt_path)
    if not isinstance(receipt, dict):
        raise ContractError("receiver receipt must be an object")
    kind, stage, detail, replica = inspect_receiver(receipt, case, legacy=digest == RECEIVER_ARCHIVE_SHA256)
    status, action = {
        "failed_check": ("blocked", "inspect_failed_check"),
        "missing_evidence": ("awaiting_evidence", "collect_stage_evidence"),
        None: ("worker_observed", "none"),
    }[kind]
    boundary = {"stage": stage, "kind": kind} if stage else None
    if boundary is not None and replica is not None:
        boundary["replica"] = replica
    result = _result("receiver_admission", {"receipt": digest}, status, action, detail,
                     run_id=receipt.get("job_id"), boundary=boundary,
                     last_verified_stage="native_generation" if kind is None else None)
    result["case"] = case
    result["evidence_mode"] = "archived_receipt"
    return result


def nccl_publication_evidence(receipt_path: Path, epoch: int) -> dict:
    receipt, digest = load_json_with_sha256(receipt_path)
    if epoch < 1 or not isinstance(receipt, dict):
        raise ContractError("NCCL publication requires an object receipt and a positive epoch")
    if digest == nccl_publication.ARCHIVE_SHA256:
        receipt = nccl_publication.project_archive(receipt)
    kind, stage, detail, replica = nccl_publication.inspect(receipt, epoch)
    status, action = {
        "failed_check": ("blocked", "inspect_failed_check"),
        "missing_evidence": ("awaiting_evidence", "collect_stage_evidence"),
        None: ("worker_observed", "none"),
    }[kind]
    boundary = {"stage": stage, "kind": kind} if stage else None
    if boundary is not None and replica is not None:
        boundary["replica"] = int(replica)
    result = _result("nccl_publication", {"receipt": digest}, status, action, detail,
                     run_id=receipt.get("run_id"), boundary=boundary,
                     last_verified_stage="token_logprob" if kind is None else None)
    result["epoch"] = epoch
    result["evidence_mode"] = "archived_receipt"
    return result


def publication_roster_evidence(receipt_path: Path) -> dict:
    receipt, digest = load_json_with_sha256(receipt_path)
    schema = receipt.get("schema")
    if schema == coordinator_recovery.SCHEMA:
        return _coordinator_recovery_evidence(receipt, digest)
    if schema == coordinator_recovery.NATIVE_GRPO_SCHEMA:
        return _coordinator_grpo_evidence(receipt, digest)
    if schema == grpo_apply_omission.SCHEMA:
        return _grpo_apply_omission_evidence(receipt, digest)
    if schema == ascend_replica_scale.SCHEMA:
        return _ascend_replica_scale_evidence(receipt, digest)
    if schema == grpo_replica_gate.SCHEMA:
        return _grpo_replica_gate_evidence(receipt, digest)
    if schema == grpo_worker_restart.SCHEMA:
        return _grpo_worker_restart_evidence(receipt, digest)
    summary = publication_roster.audit(receipt)
    scope = receipt["scope"]
    verdict = summary["verdict"]
    status, action = {
        "verified": ("worker_observed", "none"),
        "failed_check": ("blocked", "inspect_failed_check"),
        "missing_evidence": ("awaiting_evidence", "collect_stage_evidence"),
    }[verdict]
    stage = "publication_readback"
    boundary = None
    if verdict == "verified":
        detail = "Every declared replica and TP rank matches the publisher's current digest and worker identity."
    else:
        next_checks = {
            "foreign": "Discard the foreign receipt and collect a readback for this publication",
            "wrong_worker": "Read back from the worker incarnation declared for this publication",
            "stale": "Check the active shard against the publisher and reread after repair",
            "duplicate": "Check the collector's replica and TP rank binding before retrying",
            "unexpected": "Check the observed coordinate against the declared rollout roster",
            "missing": "Collect the missing readback for the current publication",
        }
        reason = next(code for code in next_checks if code in summary["first"])
        slot = summary["first"][reason]
        detail = f"Replica {slot['replica']}, TP rank {slot['tp_rank']}. {next_checks[reason]}."
        boundary = {"stage": stage, "kind": verdict, "reason": reason, **slot}
    result = _result("publication_roster", {"receipt": digest}, status, action, detail,
                     run_id=scope["run"], boundary=boundary,
                     last_verified_stage=stage if verdict == "verified" else None)
    result.update(update=scope["update"], publication_scope=scope, publication_roster=summary)
    return result


def _coordinator_recovery_evidence(receipt: dict, digest: str) -> dict:
    """Project a complete archived coordinator recovery into diagnose v1."""
    checked = coordinator_recovery.audit(receipt)
    summary = checked["archived_summary"]
    result = _result("coordinator_recovery", {"receipt": digest}, "worker_observed", "none",
                     "The reopened coordinator rejected all prior readbacks and verified the current readbacks.",
                     run_id=summary["recovered_scope"]["run"],
                     last_verified_stage="publication_readback")
    result.update(coordinator_recovery=summary,
                  stale_publication=checked["stale_report"],
                  fresh_publication=checked["fresh_report"])
    return result


def _coordinator_grpo_evidence(receipt: dict, digest: str) -> dict:
    kind, stage, detail, last = coordinator_recovery.inspect_native_grpo(receipt)
    status, action = {
        "failed_check": ("blocked", "inspect_failed_check"),
        "missing_evidence": ("awaiting_evidence", "collect_stage_evidence"),
        None: ("worker_observed", "none"),
    }[kind]
    boundary = {"stage": stage, "kind": kind} if kind else None
    result = _result("coordinator_grpo_recovery", {"receipt": digest}, status, action, detail,
                     last_verified_stage=last, boundary=boundary)
    result.update(
        evidence_mode="native_summary",
        coordinator_grpo_recovery={
            "capture_inputs_manifest_sha256": receipt["capture_inputs_manifest_sha256"],
            "generated_tokens_while_held": receipt.get("generated_tokens_while_held"),
            "delivered_tokens_while_held": receipt.get("delivered_tokens_while_held"),
            "first_reply_policy": receipt.get("first_reply_policy"),
            "first_reply_tokens": receipt.get("first_reply_tokens"),
            "first_reply_actor_loss_matches": receipt.get("first_reply_actor_loss_matches"),
            "rollout_logprobs_checked": False,
        },
    )
    return result


def _grpo_apply_omission_evidence(receipt: dict, digest: str) -> dict:
    kind, stage, rank, detail, last = grpo_apply_omission.inspect(receipt)
    status, action = {
        "failed_check": ("blocked", "inspect_failed_check"),
        "missing_evidence": ("awaiting_evidence", "collect_stage_evidence"),
        None: ("worker_observed", "none"),
    }[kind]
    boundary = {"stage": stage, "kind": kind} if kind else None
    if boundary is not None and rank is not None:
        boundary["rank"] = rank
    result = _result("grpo_apply_omission", {"receipt": digest}, status, action, detail,
                     last_verified_stage=last, boundary=boundary)
    result.update(
        evidence_mode="native_summary",
        update=receipt.get("fault_update"),
        grpo_apply_omission={
            "receipt_manifest_sha256": receipt["receipt_manifest_sha256"],
            "skipped_tp_rank": receipt.get("skipped_tp_rank"),
            "skipped_shard_matched_prior_policy": receipt.get("skipped_shard_matched_prior_policy"),
            "skipped_shard_matches_current_publisher": receipt.get("skipped_shard_matches_current_publisher"),
            "blocked": receipt.get("blocked"),
            "repaired_tp_ranks": receipt.get("repaired_tp_ranks"),
            "first_reply_policy": receipt.get("first_reply_policy"),
            "first_reply_tokens": receipt.get("first_reply_tokens"),
            "actor_loss_matches": receipt.get("actor_loss_matches"),
            "rollout_logprobs_checked": False,
        },
    )
    return result


def _ascend_replica_scale_evidence(receipt: dict, digest: str) -> dict:
    kind, stage, replicas, last = ascend_replica_scale.inspect(receipt)
    status, action, detail = {
        "failed_check": ("blocked", "inspect_failed_check", "The saved observations disagree with the comparison."),
        "missing_evidence": ("awaiting_evidence", "collect_stage_evidence", "Collect the missing replica observations."),
        None: ("worker_observed", "none", "Both TP2 rollout comparisons matched their saved observations."),
    }[kind]
    boundary = {"stage": stage, "kind": kind} if kind else None
    if boundary is not None and replicas is not None:
        boundary["replicas"] = replicas
    result = _result("ascend_replica_scale", {"receipt": digest}, status, action, detail,
                     last_verified_stage=last, boundary=boundary)
    result.update(evidence_mode="native_summary", ascend_replica_scale={
        key: receipt.get(key) for key in ("source_manifest_sha256", "arms", "accounting")
    })
    return result


def _grpo_replica_gate_evidence(receipt: dict, digest: str) -> dict:
    kind, stage, detail, last = grpo_replica_gate.inspect(receipt)
    status, action = {
        "failed_check": ("blocked", "inspect_failed_check"),
        "missing_evidence": ("awaiting_evidence", "collect_stage_evidence"),
        None: ("worker_observed", "none"),
    }[kind]
    boundary = {"stage": stage, "kind": kind} if kind else None
    result = _result("grpo_replica_gate", {"receipt": digest}, status, action, detail,
                     last_verified_stage=last, boundary=boundary)
    result.update(
        evidence_mode="native_summary",
        grpo_replica_gate={key: receipt.get(key) for key in (
            "topology", "receipt_manifest_sha256", "stale", "missing", "repaired", "first_replies",
        )},
    )
    return result


def _grpo_worker_restart_evidence(receipt: dict, digest: str) -> dict:
    kind, stage, detail, last, summary = grpo_worker_restart.inspect(receipt)
    status, action = {
        "failed_check": ("blocked", "inspect_failed_check"),
        "missing_evidence": ("awaiting_evidence", "collect_stage_evidence"),
        None: ("worker_observed", "none"),
    }[kind]
    boundary = {"stage": stage, "kind": kind} if kind else None
    result = _result("grpo_worker_restart", {"receipt": digest}, status, action, detail,
                     last_verified_stage=last, boundary=boundary)
    result.update(evidence_mode="native_summary", grpo_worker_restart=summary)
    return result


def checkpoint_publication_evidence(receipt_path: Path, case: str) -> dict:
    receipt, digest = load_json_with_sha256(receipt_path)
    kind, stage, detail, rank, measured = checkpoint_publication.inspect(receipt, case)
    status, action = {
        "failed_check": ("blocked", "inspect_failed_check"),
        "missing_evidence": ("awaiting_evidence", "collect_stage_evidence"),
        None: ("worker_observed", "none"),
    }[kind]
    boundary = {"stage": stage, "kind": kind} if stage else None
    if boundary is not None and rank is not None:
        boundary["rank"] = rank
    result = _result("checkpoint_publication", {"receipt": digest}, status, action, detail,
                     run_id=receipt.get("run_id"), boundary=boundary,
                     last_verified_stage="token_logprob" if kind is None else None)
    result.update(case=case, evidence_mode="archived_receipt", checkpoint_publication=measured)
    return result


def native_update_evidence(spec_path: Path, receipt_path: Path, case: str) -> dict:
    spec, spec_sha = load_json_with_sha256(spec_path)
    receipt, receipt_sha = load_json_with_sha256(receipt_path)
    checked = native_update.audit(spec, receipt, case)
    outcome, boundary = checked["outcome"], checked["first_boundary"]
    status, action, detail = {
        "aligned": ("worker_observed", "none",
                    "Both publication and first-request loss evidence agree within the sampled scope."),
        "scope_mismatch": ("blocked", "inspect_failed_check",
                           "Select the receipt for this candidate, attempt and update."),
        "mismatch": ("blocked", "inspect_failed_check",
                     "Inspect the reported boundary and collect fresh readbacks before release."),
        "missing_evidence": ("awaiting_evidence", "collect_stage_evidence",
                             "Collect the missing observations for this attempt before release."),
    }[outcome]
    first_kind = checked["findings"][0]["kind"] if checked.get("findings") else outcome
    result = _result("native_update", {"spec": spec_sha, "receipt": receipt_sha}, status, action, detail,
                     last_verified_stage="loss" if outcome == "aligned" else None,
                     boundary={"stage": boundary, "kind": first_kind} if boundary else None)
    result["native_update"] = checked
    return result


def add_arguments(parser: argparse.ArgumentParser, *, include_format: bool = False) -> None:
    if include_format:
        parser.add_argument("--format", choices=("json", "text"), default="json")
        parser.add_argument("--exit-policy", choices=("report", "ci"), default="report",
                            help="ci: 10 for blocked, 20 for incomplete or unsupported evidence; default: 0 for any report")
    commands = parser.add_subparsers(dest="adapter", required=True)
    launch = commands.add_parser("launch", help="check a launch specification and trace")
    launch.add_argument("spec", type=Path)
    launch.add_argument("trace", type=Path)
    launch.add_argument("--job", type=Path, help="optional run-bound job state JSON")
    launcher = commands.add_parser("launcher", help="check one captured launcher update")
    launcher.add_argument("capture_dir", type=Path)
    launcher.add_argument("--job-id", required=True)
    launcher.add_argument("--step", type=int, required=True)
    capture = commands.add_parser("capture", help="inspect a saved launcher, rollout admission or multimodal reload")
    capture.add_argument("path", type=Path)
    capture.add_argument("--job-id")
    capture.add_argument("--step", type=int)
    capture.add_argument("--restart-receipt", type=Path, help="native A800 GRPO restart receipt with loss and Slurm rows")
    worker = commands.add_parser("worker", help="check a registered stock worker receipt")
    worker.add_argument("receipt", type=Path)
    worker.add_argument("--profile", type=Path, help="explicit trusted admission profile JSON")
    bf16 = commands.add_parser("bf16-reload", help="check one arm of a captured BF16 CUDA IPC publication")
    bf16.add_argument("receipt", type=Path)
    bf16.add_argument("--case", choices=BF16_RELOAD_CASES, required=True)
    receiver = commands.add_parser("receiver-admission", help="replay a two-replica rollout receiver receipt")
    receiver.add_argument("receipt", type=Path)
    receiver.add_argument("--case", choices=RECEIVER_CASES, required=True)
    nccl = commands.add_parser("nccl-publication", help="replay NCCL, CUDA IPC and native weight readback")
    nccl.add_argument("receipt", type=Path)
    nccl.add_argument("--epoch", type=int, required=True)
    checkpoint = commands.add_parser("checkpoint-publication", help="audit one saved optimizer checkpoint through rollout")
    checkpoint.add_argument("receipt", type=Path)
    checkpoint.add_argument("--case", choices=checkpoint_publication.CASES, required=True)
    diffusion = commands.add_parser("diffusion", help="check an unmerged BF16 diffusion LoRA-A receipt")
    diffusion.add_argument("receipt", type=Path)
    diffusion_step = commands.add_parser("diffusion-step", help="replay FlowGRPO step-1 LoRA B publication and a later rollout")
    diffusion_step.add_argument("run_dir", type=Path)
    vllm_weight = commands.add_parser("vllm-weight-update", help="project one rank-local vLLM weight update audit")
    vllm_weight.add_argument("spec", type=Path)
    vllm_weight.add_argument("evidence", type=Path)
    vllm_group = commands.add_parser("vllm-weight-update-group", help="check declared vLLM rank coverage for one update")
    vllm_group.add_argument("spec", type=Path)
    vllm_group.add_argument("evidence", type=Path)
    native = commands.add_parser("native-update", help="join native weights, first request and trainer loss")
    native.add_argument("spec", type=Path)
    native.add_argument("receipt", type=Path)
    native.add_argument("--case", required=True, help="expected attempt from the independent specification")
    derived = commands.add_parser("derived-state", help="check active derived weights against a scoped cold load")
    derived.add_argument("receipt", type=Path)
    request_adapter = commands.add_parser("request-adapter", help="check LoRA routing for a rollout request")
    request_adapter.add_argument("receipt", type=Path)
    adapter_stream = commands.add_parser("request-adapter-stream", help="check an in-flight LoRA token stream")
    adapter_stream.add_argument("receipt", type=Path)
    roster = commands.add_parser("publication-roster", help="check replica readbacks or replay a coordinator recovery receipt")
    roster.add_argument("receipt", type=Path)
    resumed_update = commands.add_parser("resume-update", help="check saved synchronous or asynchronous first-update evidence")
    resumed_update.add_argument("receipt", type=Path)
    resumed_update.add_argument("--case", choices=_TP2_ADMISSION_CASES,
                                help="select an archived Ascend GRPO TP2 admission observation")


def diagnose(args: argparse.Namespace) -> dict:
    if args.adapter == "launch":
        return launch_evidence(args.spec, args.trace, args.job)
    if args.adapter == "launcher":
        return launcher_evidence(args.capture_dir, args.job_id, args.step)
    if args.adapter == "capture":
        return capture_evidence(args.path, args.job_id, args.step, restart_receipt=args.restart_receipt)
    if args.adapter == "worker":
        return worker_evidence(args.receipt, profile=args.profile)
    if args.adapter == "bf16-reload":
        return bf16_reload_evidence(args.receipt, args.case)
    if args.adapter == "receiver-admission":
        return receiver_admission_evidence(args.receipt, args.case)
    if args.adapter == "nccl-publication":
        return nccl_publication_evidence(args.receipt, args.epoch)
    if args.adapter == "publication-roster":
        return publication_roster_evidence(args.receipt)
    if args.adapter == "checkpoint-publication":
        return checkpoint_publication_evidence(args.receipt, args.case)
    if args.adapter == "diffusion-step":
        return diffusion_step_evidence(args.run_dir)
    if args.adapter == "vllm-weight-update":
        return vllm_weight_update_evidence(args.spec, args.evidence)
    if args.adapter == "vllm-weight-update-group":
        return vllm_weight_update_group_evidence(args.spec, args.evidence)
    if args.adapter == "native-update":
        return native_update_evidence(args.spec, args.receipt, args.case)
    if args.adapter == "derived-state":
        return derived_state_evidence(args.receipt)
    if args.adapter == "request-adapter":
        return request_adapter_evidence(args.receipt)
    if args.adapter == "request-adapter-stream":
        return adapter_stream_evidence(args.receipt)
    if args.adapter == "resume-update":
        return resumed_update_evidence(args.receipt, args.case)
    return diffusion_evidence(args.receipt)


def render_text(result: dict) -> str:
    lines = [f"Status: {result['check_status']}",
             f"Next action: {result['next_action']['kind']} — {result['next_action']['detail']}"]
    if result["adapter"] == "native_update":
        capture = result["native_update"]
        lines.insert(0, f"Native vLLM update {capture['binding']['update']} ({capture['case']})")
        lines.append(f"First boundary: {capture['first_boundary'] or 'none'} ({capture['outcome']})")
        for field in ("mismatched_transfer_ranks", "missing_transfer_ranks",
                      "mismatched_worker_ranks", "missing_worker_ranks"):
            if capture.get(field):
                lines.append(f"{field.replace('_', ' ').capitalize()}: {', '.join(capture[field])}")
        if capture.get("request"):
            request = capture["request"]
            lines.append(f"First request: {request['decision']}, policy {request['policy'] or 'none'}, "
                         f"{request['generated']} generated, {request['delivered']} delivered")
        if capture.get("actual_loss_matches") is not None:
            lines.append(f"Actual loss matches: {capture['actual_loss_matches']}")
    if result["adapter"] == "vllm_mm_reload":
        capture = result["vllm_mm_reload"]
        lines.insert(0, f"vLLM multimodal checkpoint reload, run {result['run_id']}")
        for key, label in (
                ("weight_reload", "Weight reload RPC"), ("prefix_cache_reset", "Prefix-cache reset"),
                ("encoder_cache_reset", "Explicit encoder-cache reset"), ("first_request", "First repeated request")):
            lines.append(f"{label}: {capture[key] or 'unobserved'}")
        if capture["first_request_error"]:
            lines.append(f"First request error: {capture['first_request_error']}")
        count = capture["first_request_returned_tokens"]
        if count is not None:
            lines.append(f"First request returned tokens: {count}")
        if result.get("capture_missing"):
            lines.append("Missing evidence: " + ", ".join(result["capture_missing"]))
    if result["adapter"] == "ascend_grpo_tp2_admission":
        admission = result["tp2_admission"]
        lines.insert(0, f"Ascend GRPO TP2 update {admission['update']} ({result['case']})")
        for ranks, label in ((admission["stale_ranks"], "Stale TP ranks"),
                             (admission["missing_ranks"], "Missing TP rank readbacks")):
            if ranks:
                lines.append(f"{label}: {', '.join(map(str, ranks))}")
        counts = admission["before_admission"]
        lines.append(f"Before admission: {counts['generated_tokens']} generated tokens, "
                     f"{counts['delivered_tokens']} delivered tokens")
    if result["adapter"] == "launcher_update":
        lines.insert(0, f"Job {result['run_id']}, step {result['observed_update']['step']}")
    if result["adapter"] == "grpo_startup_capture":
        startup = result["grpo_startup_capture"]
        lines.insert(0, f"Native GRPO launcher, job {result['run_id']}, phase {startup['driver_phase']}")
        if startup["launcher_exit_code"] is not None:
            lines.append(f"Launcher exit code: {startup['launcher_exit_code']}")
    if result["adapter"] == "grpo_restart_capture":
        capture = result["grpo_restart_capture"]
        lines.insert(0, f"Native GRPO restart publication, job {result['run_id']}, step 0")
        for row in capture["replicas"]:
            lines.append(f"Replica {row['replica']}: update {row['update_id']}, "
                         f"TP readbacks {row['tp_ranks']}")
        history = capture["historical_stale_rejection"]
        if history is not None:
            lines.append(f"Historical late receipt: replica {history['replica']} TP rank {history['injected_tp_rank']}, "
                         f"update {history['update_id']}; missing ranks {history['late_missing_ranks']}")
            lines.append(f"Action at rejection: {history['next_action']}")
        if result["capture_missing"]:
            lines.append("Missing: " + ", ".join(result["capture_missing"]))
        if result["capture_conflicts"]:
            lines.append("Conflicts: " + ", ".join(result["capture_conflicts"]))
    if "grpo_run_evidence" in result:
        run = result["grpo_run_evidence"]
        exit_record = run.get("launcher_exit")
        if exit_record:
            lines.append(f"Launcher exit: {exit_record['code']} at {exit_record['phase'] or 'unknown phase'}")
        for component in run.get("scheduler_termination", ()):
            lines.append(f"Slurm termination: {component['job_id']} {component['state']} ({component['exit_code']}).")
        first = run["first_abnormal"]
        if first:
            lines.append(f"First observed abnormal boundary: {first['stage']}")
        lines.append(f"Publication release: {run['publication_release']}")
        batch = run["first_batch_actual_loss"]
        if batch["status"] == "verified_exactly_once":
            lines.append(f"First batch: {batch['matched_exactly_once']}/{batch['reply_count']} trajectories "
                         "entered actual actor loss exactly once.")
        else:
            lines.append(f"First batch actual loss: {batch['status']}")
            if batch.get("first_loss_unsealed"):
                ranks = batch["observed_loss_rows_by_rank"]
                counts = ", ".join(f"rank {rank}: {count}" for rank, count in ranks.items())
                lines.append(f"First actor loss was not sealed. Observed loss rows: {counts or 'none'}.")
            if "policy_mismatch_replicas" in batch:
                lines.append(f"First reply policy mismatch on replicas {batch['policy_mismatch_replicas']}.")
            if "missing_loss_ranks" in batch and batch["missing_loss_ranks"]:
                lines.append(f"Actor loss ranks observed: {batch['observed_loss_ranks']}. "
                             f"Missing: {batch['missing_loss_ranks']}.")
            if "observed_matching_trajectories" in batch:
                lines.append(f"Observed loss rows match {batch['observed_matching_trajectories']} distinct trajectories.")
            for issue in batch.get("native_event_issues", ()):
                lines.append(f"Native event {issue['file']}:{issue['line']}: {issue['kind']}")
        bill = run["slurm_parent"]
        if bill["status"] == "verified":
            lines.append(f"Slurm parent {bill['job_id']}: {bill['card_seconds']:,} card-seconds "
                         f"({bill['card_hours']:.4f} card-hours)")
        else:
            lines.append(f"Slurm parent {bill['job_id']}: {bill['status']}. {bill['detail']}")
    if result["adapter"] == "publication_roster":
        roster = result["publication_roster"]
        lines.insert(0, f"Publication readbacks for update {result['update']}: "
                        f"{roster['observed_slots']} receipts, {roster['expected_slots']} declared slots")
        for reason, count in roster["counts"].items():
            if count:
                slot = roster["first"][reason]
                lines.append(f"{reason}: {count} (first: replica {slot['replica']}, TP rank {slot['tp_rank']})")
    if result["adapter"] == "coordinator_recovery":
        summary = result["coordinator_recovery"]
        completed = summary["completed_device_projections"]
        resumed = completed["after_fresh_readback"] - completed["after_stale_rejection"]
        lines.insert(0, f"Coordinator recovery for update {summary['recovered_scope']['update']}: "
                        f"{resumed} completed device projections after re-verification")
        lines.append("RL tokens: not measured by this archived coordinator receipt")
    if result["adapter"] == "coordinator_grpo_recovery":
        summary = result["coordinator_grpo_recovery"]
        lines.insert(0, "A800 TP2 GRPO recovery · saved launcher summary")
        for field, label in (
            ("generated_tokens_while_held", "Paused engine-generated tokens"),
            ("delivered_tokens_while_held", "Paused delivered tokens"),
            ("first_reply_policy", "First admitted request policy"),
            ("first_reply_tokens", "First admitted request reply tokens"),
            ("first_reply_actor_loss_matches", "First admitted request matches in actor loss inputs"),
        ):
            value = summary[field]
            lines.append(f"{label}: {value if value is not None else 'unknown'}")
    if result["adapter"] == "grpo_apply_omission":
        summary = result["grpo_apply_omission"]
        lines.insert(0, f"A800 TP2 GRPO apply omission, update {result['update']}")
        blocked = summary["blocked"] or {}
        for arm, label in (("stale", "Stale active weight"), ("missing", "Missing readback")):
            counters = blocked.get(arm) or {}
            lines.append(f"{label}: {counters.get('generated_tokens', 'unknown')} generated, "
                         f"{counters.get('delivered_tokens', 'unknown')} delivered")
        lines.append(f"First reply: policy {summary['first_reply_policy']}, "
                     f"{summary['first_reply_tokens']} tokens, "
                     f"{summary['actor_loss_matches']} matched actor loss inputs")
    if result["adapter"] == "ascend_replica_scale":
        lines.insert(0, "Ascend 950DT BF16 rollout · two versus four TP2 replicas")
        if result["check_status"] == "worker_observed":
            summary = result["ascend_replica_scale"]
            for arm in sorted(summary["arms"], key=lambda row: row["replicas"]):
                timing = arm["repaired"]
                lines.append(
                    f"{arm['replicas']} replicas ({arm['cards']} cards): zero tokens generated or delivered "
                    f"during each hold, reopen in {timing['hold_to_release_ms']:.3f} ms from stale observation, "
                    f"all first replies and counters confirmed {timing['release_to_first_replies_ms']:.3f} ms later"
                )
            accounting = summary["accounting"]
            lines.append(f"All attempts: {accounting['container_card_nanoseconds'] / 3.6e12:.3f} container card-hours, "
                         f"{accounting['reservation_card_nanoseconds'] / 3.6e12:.3f} reserved card-hours")
    if result["adapter"] == "grpo_worker_restart":
        lines.insert(0, "A800 BF16 GRPO worker restart · two TP2 replicas")
        if result["check_status"] == "worker_observed":
            summary = result["grpo_worker_restart"]
            lines.append("Both replicas held native generation and delivery at zero in both control windows.")
            lines.append("Both arms matched 32 unique first-batch replies to actual actor loss exactly once.")
            for arm in ("healthy", "recovery"):
                milliseconds = ", ".join(f"{ns / 1e6:.3f}" for ns in summary[f"{arm}_gate_ns"])
                lines.append(f"{arm.capitalize()} gate by replica: {milliseconds} ms")
            lines.append(f"Rebuild: {summary['rebuild_ns'] / 1e9:.3f} s, "
                         f"trainer republication and gate: {summary['republish_ns'] / 1e9:.3f} s")
            total = summary["total_card_seconds"]
            lines.append(f"All parent allocations: {total:,} card-seconds ({total / 3600:.4f} card-hours)")
    if result["adapter"] == "grpo_replica_gate":
        summary = result["grpo_replica_gate"]
        lines.insert(0, "A800 BF16 GRPO · two TP2 replicas on separate nodes")
        for arm, label in (("stale", "Stale active weight"), ("missing", "Missing readback")):
            values = summary[arm] or {}
            lines.append(f"{label}: generated {values.get('generated_by_replica')}, "
                         f"delivered {values.get('delivered_by_replica')} by replica")
        for row in summary["first_replies"] or ():
            lines.append(f"Replica {row['replica']}: policy {row.get('policy')}, "
                         f"{row.get('tokens')} reply tokens, "
                         f"{row.get('actual_loss_matches')} matched actor loss inputs")
    if result["adapter"] == "rollout_admission_capture":
        capture = result["admission_capture"]
        lines.insert(0, f"Rollout admission, job {result['run_id']}, update {capture['step']}")
        old_request = capture["old_request"]
        if old_request is not None:
            for field, label in (("engine_generated_tokens", "Old request engine-generated tokens (cumulative)"),
                                 ("delivered_tokens", "Old request delivered tokens")):
                count = old_request[field]
                lines.append(f"{label}: {count if count is not None else 'unknown'}")
        failure = capture["failure"]
        if failure is not None:
            for field, label in (
                ("pending_new_rejected", "New request rejected while pause pending"),
                ("failed_new_rejected", "New request rejected after pause failure"),
                ("new_engine_entries", "New request native engine entries"),
                ("early_resume_rejected", "Early resume rejected"),
                ("engine_resume_entries", "Native resume entries"),
                ("optimizer_or_publication_entries", "Failed window optimizer or publication entries"),
            ):
                value = failure[field]
                if type(value) is bool:
                    value = "yes" if value else "no"
                lines.append(f"{label}: {value if value is not None else 'unknown'}")
        recovery = capture["recovery"]
        if recovery["pause_confirmed"] is True:
            lines.append("Server pause confirmed")
        if recovery["actor_updates"] is not None and recovery["publications"] is not None:
            lines.append(f"Subsequent update: {recovery['actor_updates']} optimizer step, "
                         f"{recovery['publications']} publication")
        if recovery["worker_loss_rows"] is not None:
            lines.append(f"Worker loss: {recovery['worker_loss_rows']} rows, "
                         f"{recovery['worker_loss_denominator']} effective tokens")
        first = recovery["first_request_after_resume"]
        if first is not None:
            lines.append(f"First request after resume: update {first['request_step']}, "
                         f"{first['token_count']} tokens, {first['logprob_count']} logprobs")
        if result.get("capture_missing"):
            lines.append("Missing evidence: " + ", ".join(result["capture_missing"]))
    if result["adapter"] == "bf16_reload":
        lines.insert(0, f"Archived BF16 rollout publication: {result['case']}")
    if result["adapter"] == "nccl_publication":
        lines.insert(0, f"Archived NCCL publication — epoch {result['epoch']}")
    if result["adapter"] == "checkpoint_publication":
        lines.insert(0, f"Archived checkpoint publication — {result['case']}")
        rank = (result["observed_boundary"] or {}).get("rank")
        if rank is not None:
            lines.append(f"Affected rank: {rank}")
    if result["adapter"] == "receiver_admission":
        lines.insert(0, f"Archived rollout receiver admission — {result['case']}")
    if result["adapter"] == "request_adapter":
        lines.insert(0, f"Update {result['update_id']}, request {result['request_id']}, rank {result['worker_rank']}")
        lines.extend(f"{stage}: {status}" for stage, status in result["stage_checks"].items())
    if result["adapter"] == "resumed_update":
        update = result["resumed_update"]
        lines.insert(0, f"Resumed {update['algorithm'].upper()} update {update['checkpoint_step']} → {update['step']} ({result['run_id']})")
        for role, ranks in update.get("rank_active_tokens", {}).items():
            counts = ", ".join(f"rank {rank} {tokens:,}" for rank, tokens in ranks.items())
            lines.append(f"{role} active tokens: {update['active_tokens'][role]:,} total ({counts})")
    if result["adapter"] == "async_recovery":
        update = result["async_recovery"]
        lines.insert(0, f"Async recovery, update {update['step']}, DP rank {update['rank']} ({result['run_id']})")
        for stage, outcome in update["stages"].items():
            observed = outcome["observations"]
            count = f" ({observed} observations)" if observed is not None else ""
            lines.append(f"{stage}: {outcome['status']}{count}")
            for subject, occurrences in outcome["duplicate_ids"].items():
                lines.append(f"  Duplicate {subject}: {occurrences} occurrences")
            if "denominator" in outcome:
                lines.append(f"  Active tokens: {outcome['active_tokens']}; loss denominator: {outcome['denominator']}")
    if result["adapter"] == "late_recovery":
        update = result["late_recovery"]
        lines.insert(0, f"Late recovery, updates {update['prior_update']} → {update['resumed_update']}, "
                        f"DP rank {update['rank']} ({result['run_id']})")
        for stage, outcome in update["stages"].items():
            lines.append(f"{stage}: {outcome['status']}")
            if stage == "queue" and "reentered_ids" in outcome:
                lines.append(f"  Reentered trajectories: {len(outcome['reentered_ids'])}; "
                             f"observed overwrites: {len(outcome['overwrites'])}")
            if stage == "worker_loss" and "repeated_ids" in outcome:
                lines.append(f"  Prior trajectories consumed again: {len(outcome['repeated_ids'])}; "
                             f"final queue payloads matched: {len(outcome['matched_final_queue_ids'])}")
                lines.append(f"  Active tokens: {outcome['active_tokens']}; "
                             f"loss denominator: {outcome['denominator']} ({outcome['denominator_status']})")
    if result["adapter"] == "owned_abort":
        update = result["owned_abort"]
        lines.insert(0, f"Rollout abort, update {update['step']}, rank {update['rank']} ({update['evidence_kind']})")
        for stage, outcome in update["stages"].items():
            lines.append(f"{stage}: {outcome['status']}")
    if result["adapter"] == "engine_abort":
        lines.insert(0, f"Rollout engine abort ({result['run_id']})")
        for stage, outcome in result["engine_abort"]["stages"].items():
            lines.append(f"{stage}: {outcome['status']}")
            if stage == "scheduler_terminal" and "output_tokens" in outcome:
                lines.append(f"  Scheduler: {outcome['scheduler_status']}; generated tokens: {outcome['output_tokens']}")
            if stage == "first_after_resume" and "tokens" in outcome:
                lines.append(f"  First request: {outcome['tokens']} tokens; {outcome['logprobs']} logprobs")
    if result["adapter"] == "grpo_launcher":
        lines.insert(0, f"Ascend synchronous GRPO launcher ({result['run_id']})")
        launcher = result["grpo_launcher"]
        for stage, outcome in launcher["stages"].items():
            lines.append(f"{stage}: {outcome['status']}")
        if "loss_request_readbacks" in launcher:
            coverage = launcher["loss_request_readbacks"]
            lines.append(f"Loss inputs with worker weight readback: {coverage['observed']} of {coverage['total']}")
    if result["adapter"] == "grpo_loss_cohort":
        cohort = result["grpo_loss_cohort"]
        if "arms" in cohort:
            lines.append(f"Matched loss inputs: {cohort['cohort_rows']} rows, {cohort['active_loss_tokens']} active tokens")
            for arm, observation in cohort["arms"].items():
                coverage = observation["readbacks"]
                lines.append(f"{arm}: {observation['status']} "
                             f"({coverage['observed']} of {coverage['total']} sampled readbacks)")
    if result["last_verified_stage"] is not None:
        lines.append(f"Last verified stage: {result['last_verified_stage']}")
    if result["observed_boundary"] is not None:
        boundary = result["observed_boundary"]
        lines.append(f"Boundary: {boundary['stage']} ({boundary['kind']})")
    if result["adapter"] == "vllm_weight_update_group":
        for field, label in (("declared_ranks", "Expected ranks"),
                             ("observed_ranks", "Observed ranks"),
                             ("missing_ranks", "Missing ranks")):
            lines.append(f"{label}: {', '.join(result[field]) or 'none'}")
        if result.get("request_scope") == "engine":
            requests = result["engine_requests"]
            boundary = requests["observed_boundary"]
            location = f", boundary {boundary['stage']} ({boundary['kind']})" if boundary else ""
            lines.append(f"Engine requests: {requests['check_status']}{location}")
        for rank, row in result["rank_results"].items():
            boundary = row["observed_boundary"]
            location = f", boundary {boundary['stage']} ({boundary['kind']})" if boundary else ""
            last = row["last_verified_stage"]
            verified = f", last verified {last}" if last is not None else ""
            lines.append(f"Rank {rank}: {row['check_status']}{verified}{location}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    try:
        output = diagnose(args)
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
