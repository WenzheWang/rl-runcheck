"""Compare measured RL update windows without summing overlapping phases.

Usage: python -m rl_fault_proxy.rl_performance comparison.json
The input is a small JSON manifest with ``baseline``, ``candidate``,
``allowed_changes``, ``precision_check``, ``quality_audit`` and ``preregistration``.
It accepts the JSON output of :mod:`rl_fault_proxy.paired_quality` as the
quality audit. All provenance beyond fields checked here remains a declaration.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from .paired_quality import ValidationError, load_json


_FIXED = ("workload_sha256", "model_revision", "device_sku", "samples_per_update",
          "updates", "token_budget_per_update")
_PHASES = {"actor", "rollout", "sync", "prefill", "decode", "long_tail",
           "reference", "ref", "reward", "critic", "eval", "checkpoint", "wait", "queue"}
_CONFIG_KEYS = set(_FIXED) | {"precision", "policy_lag", "settings"}
_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")


def _mapping(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValidationError(f"{label} must be an object")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValidationError(f"{label} must be a nonempty trimmed string")
    return value


def _number(value: Any, label: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValidationError(f"{label} must be a finite {'positive' if positive else 'nonnegative'} number")
    return float(value)


def _integer(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValidationError(f"{label} must be a positive integer")
    return value


def _union(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals.sort()
    start, end = intervals[0]
    total = 0.0
    for next_start, next_end in intervals[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return total + end - start


def _arm(value: Any, label: str) -> dict:
    arm = _mapping(value, label)
    run_id = _text(arm.get("run_id"), f"{label}.run_id")
    checkpoint_id = _text(arm.get("checkpoint_id"), f"{label}.checkpoint_id")
    config = _mapping(arm.get("config"), f"{label}.config")
    if set(config) != _CONFIG_KEYS:
        raise ValidationError(f"{label}.config must contain exactly {sorted(_CONFIG_KEYS)}")
    for key in _FIXED:
        if key not in config:
            raise ValidationError(f"{label}.config.{key} is required")
    for key in ("workload_sha256", "model_revision", "device_sku", "precision"):
        _text(config.get(key), f"{label}.config.{key}")
    if not _SHA256.fullmatch(config["workload_sha256"]):
        raise ValidationError(f"{label}.config.workload_sha256 must be a SHA-256 digest")
    for key in ("samples_per_update", "updates", "token_budget_per_update"):
        _integer(config[key], f"{label}.config.{key}")
    _number(config.get("policy_lag"), f"{label}.config.policy_lag")
    settings = _mapping(config.get("settings"), f"{label}.config.settings")
    for key in settings:
        _text(key, f"{label}.config.settings key")
    window = _mapping(arm.get("window"), f"{label}.window")
    cards = _integer(window.get("actual_cards"), f"{label}.window.actual_cards")
    updates = window.get("updates")
    if not isinstance(updates, list) or len(updates) != config["updates"]:
        raise ValidationError(f"{label}.window.updates must cover exactly config.updates")
    parsed = []
    for index, update in enumerate(updates):
        item = _mapping(update, f"{label}.window.updates[{index}]")
        step = _integer(item.get("step"), f"{label}.window.updates[{index}].step")
        start = _number(item.get("start_s"), f"{label}.window.updates[{index}].start_s")
        end = _number(item.get("end_s"), f"{label}.window.updates[{index}].end_s")
        if end <= start:
            raise ValidationError(f"{label}.window.updates[{index}] has nonpositive duration")
        if parsed and (step != parsed[-1][0] + 1 or start < parsed[-1][2]):
            raise ValidationError(f"{label}.window.updates must be consecutive, ordered, nonoverlapping")
        parsed.append((step, start, end))
    phase_intervals: dict[str, list[tuple[float, float]]] = {role: [] for role in _PHASES}
    phases = window.get("phases", [])
    if not isinstance(phases, list):
        raise ValidationError(f"{label}.window.phases must be a list")
    for index, phase in enumerate(phases):
        item = _mapping(phase, f"{label}.window.phases[{index}]")
        role = item.get("role")
        if role not in _PHASES:
            raise ValidationError(f"{label}.window.phases[{index}].role is unsupported")
        start = _number(item.get("start_s"), f"{label}.window.phases[{index}].start_s")
        end = _number(item.get("end_s"), f"{label}.window.phases[{index}].end_s")
        if end <= start or start < parsed[0][1] or end > parsed[-1][2]:
            raise ValidationError(f"{label}.window.phases[{index}] is outside the update window")
        phase_intervals[role].append((start, end))
    duration = parsed[-1][2] - parsed[0][1]
    effective_tokens = window.get("effective_response_tokens")
    if effective_tokens is not None:
        effective_tokens = _integer(effective_tokens, f"{label}.window.effective_response_tokens")
    phase_seconds = {role: _union(intervals) for role, intervals in sorted(phase_intervals.items()) if intervals}
    hotspots = sorted(phase_seconds, key=lambda role: (-phase_seconds[role], role))
    return {"run_id": run_id, "checkpoint_id": checkpoint_id, "config": config,
            "window_seconds": duration, "seconds_per_update": duration / len(parsed),
            "first_update_step": parsed[0][0], "last_update_step": parsed[-1][0],
            "update_seconds": [{"step": step, "seconds": end - start} for step, start, end in parsed],
            "actual_cards": cards, "allocated_card_hours": duration * cards / 3600,
            "effective_response_tokens": effective_tokens,
            "effective_response_tokens_per_second": effective_tokens / duration if effective_tokens is not None else None,
            "phase_seconds": phase_seconds, "phase_hotspots": hotspots,
            "phase_interpretation": "Per-role wall unions are diagnostic; async roles may overlap and must not be summed."}


def _config_changes(base: dict, candidate: dict, allowed: Any) -> dict:
    if not isinstance(allowed, dict):
        raise ValidationError("allowed_changes must map changed config paths to reasons")
    for path, reason in allowed.items():
        _text(path, "allowed_changes path")
        _text(reason, f"allowed_changes.{path}")
    for key in _FIXED:
        if base[key] != candidate[key]:
            raise ValidationError(f"fixed workload mismatch: config.{key}")
    changed = {}
    for key in ("precision", "policy_lag"):
        if base[key] != candidate[key]:
            changed[key] = {"baseline": base[key], "candidate": candidate[key]}
    for key in set(base["settings"]) | set(candidate["settings"]):
        a, b = base["settings"].get(key), candidate["settings"].get(key)
        if a != b:
            changed[f"settings.{key}"] = {"baseline": a, "candidate": b}
    if set(changed) != set(allowed):
        raise ValidationError(f"allowed_changes must match actual changes: changed={sorted(changed)}, "
                              f"declared={sorted(allowed)}")
    return {path: {**values, "reason": allowed[path]} for path, values in sorted(changed.items())}


def _precision_gate(value: Any, candidate: dict) -> tuple[str, list[str]]:
    if not isinstance(value, dict):
        return "missing", ["precision_train_measurement", "precision_inference_measurement"]
    checks = value
    missing = []
    failed = []
    for phase in ("train", "inference"):
        check = checks.get(phase)
        if (not isinstance(check, dict) or check.get("measured") is not True
                or not isinstance(check.get("evidence_ref"), str) or not check["evidence_ref"].strip()
                or check.get("run_id") != candidate["run_id"]
                or check.get("checkpoint_id") != candidate["checkpoint_id"]):
            missing.append(f"precision_{phase}_measurement")
        elif check.get("status") != "passed":
            failed.append(f"precision_{phase}_regression")
    return ("failed" if failed else "missing" if missing else "passed", failed + missing)


def _quality_gate(audit_value: Any, registration_value: Any, baseline: dict, candidate: dict) -> tuple[str, list[str], str]:
    if audit_value is None:
        return "missing", ["paired_reward_audit"], "none"
    audit = _mapping(audit_value, "quality_audit")
    for prefix, arm in (("baseline", baseline), ("candidate", candidate)):
        if audit.get(f"{prefix}_run_id") != arm["run_id"] or audit.get(f"{prefix}_checkpoint_id") != arm["checkpoint_id"]:
            return "missing", ["paired_reward_run_or_checkpoint_binding"], "unbound_audit"
        execution = audit.get(f"{prefix}_execution")
        if (not isinstance(execution, dict)
                or execution.get("precision") != arm["config"]["precision"]
                or execution.get("hardware") != arm["config"]["device_sku"]):
            return "missing", ["paired_reward_execution_binding"], "unbound_audit"
    if audit.get("sample_role") != "heldout" or audit.get("evidence_level") != "protocol_declared_holdout_unverified":
        return "missing", ["independent_holdout_evidence"], "diagnostic_or_unverified"
    registration = registration_value if isinstance(registration_value, dict) else {}
    digest = audit.get("protocol_sha256")
    if (not isinstance(digest, str) or not _SHA256.fullmatch(digest)
            or registration.get("protocol_sha256") != digest
            or registration.get("recorded_before_run") is not True
            or not isinstance(registration.get("evidence_ref"), str)
            or not registration["evidence_ref"].strip()):
        return "missing", ["preregistered_protocol_binding"], "registration_unbound"
    lower, upper, margin = audit.get("lower_bound"), audit.get("upper_bound"), audit.get("margin")
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in (lower, upper, margin)):
        return "missing", ["paired_reward_interval"], "bound_declared"
    if not (-1 <= lower <= upper <= 1 and 0 <= margin < 1):
        return "missing", ["paired_reward_interval"], "bound_declared"
    if audit.get("verdict") == "degradation" or upper < -margin:
        return "failed", ["paired_reward_degradation"], "bound_declared"
    if audit.get("verdict") == "noninferior" and lower >= -margin:
        return "passed", [], "bound_declared"
    return "missing", ["paired_reward_noninferiority_inconclusive"], "bound_declared"


def compare(value: Any) -> dict:
    """Return a bounded performance comparison and separate evidence gates."""
    data = _mapping(value, "comparison")
    baseline = _arm(data.get("baseline"), "baseline")
    candidate = _arm(data.get("candidate"), "candidate")
    if baseline["run_id"] == candidate["run_id"]:
        raise ValidationError("baseline and candidate run_id must differ")
    if (baseline["first_update_step"] != candidate["first_update_step"]
            or baseline["last_update_step"] != candidate["last_update_step"]):
        raise ValidationError("baseline and candidate must cover the same update step window")
    changes = _config_changes(baseline["config"], candidate["config"], data.get("allowed_changes"))
    p_status, p_issues = _precision_gate(data.get("precision_check"), candidate)
    q_status, q_issues, q_level = _quality_gate(data.get("quality_audit"), data.get("preregistration"), baseline, candidate)
    base_tokens = baseline["effective_response_tokens"]
    cand_tokens = candidate["effective_response_tokens"]
    token_control = ("unmeasured" if base_tokens is None or cand_tokens is None else
                     "matched" if base_tokens == cand_tokens else "different")
    card_ratio = candidate["allocated_card_hours"] / baseline["allocated_card_hours"]
    if "failed" in (p_status, q_status):
        decision = "retain_baseline"
    elif "missing" in (p_status, q_status):
        decision = "needs_measurement"
    elif candidate["window_seconds"] >= baseline["window_seconds"]:
        decision = "retain_baseline"
    elif card_ratio > 1:
        decision = "time_cost_tradeoff_pending_provenance_review"
    elif token_control != "matched":
        decision = "time_gain_effective_token_control_unverified"
    else:
        decision = "candidate_statistically_supported_pending_provenance_review"
    speedup = baseline["window_seconds"] / candidate["window_seconds"]
    return {"schema_version": 1, "baseline": baseline, "candidate": candidate,
            "controlled_changes": changes, "end_to_end_speedup": speedup,
            "allocated_card_hours_ratio": card_ratio,
            "effective_response_token_control": token_control,
            "effective_response_token_throughput_ratio": (
                candidate["effective_response_tokens_per_second"] / baseline["effective_response_tokens_per_second"]
                if base_tokens is not None and cand_tokens is not None else None),
            "gates": {"train_inference_precision": p_status, "paired_reward": q_status,
                      "quality_evidence_level": q_level,
                      "issues": p_issues + q_issues + (["no_end_to_end_improvement"] if speedup <= 1 else [])},
            "decision": decision,
            "evidence_limit": "Times and card counts are submitted measurements. Fixed token budget does not establish equal effective response tokens; unmeasured or different token totals are disclosed above. Paired binary success rate is a proxy and does not establish continuous reward distribution or training stability. The preregistration record and its timing are declarations, not independently verified here. This tool does not verify raw traces, holdout origin, or source authenticity; statistical passage is not checkpoint release authorization."}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    args = parser.parse_args(argv)
    try:
        result = compare(load_json(args.comparison))
    except (ValidationError, OSError) as exc:
        print(f"rl_performance: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
