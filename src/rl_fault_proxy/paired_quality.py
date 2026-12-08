"""A narrow, paired correctness check for one frozen task and model.

Usage: python -m rl_fault_proxy.paired_quality protocol.json baseline.json candidate.json
The protocol digest binds the exact problem set and scoring/sampling identities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any


class ValidationError(ValueError):
    """An input cannot support the requested paired comparison."""


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValidationError(f"non-finite JSON value: {value}")


def load_json(path: str | Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"),
                          object_pairs_hook=_object_without_duplicates,
                          parse_constant=_reject_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"cannot read JSON {path}: {exc}") from exc


def _fields(value: Any, expected: set[str], location: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValidationError(f"{location} must have exactly {sorted(expected)}")
    return value


def _identity(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValidationError(f"{location} must be a non-empty, trimmed string")
    return value


def _positive_int(value: Any, location: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValidationError(f"{location} must be a positive integer")
    return value


def _probability(value: Any, location: str, *, allow_zero: bool) -> float:
    if type(value) not in (int, float):
        raise ValidationError(f"{location} must be a finite probability")
    valid = 0 <= value < 1 if allow_zero else 0 < value < 1
    if not valid or not math.isfinite(float(value)):
        raise ValidationError(f"{location} must be in {'[0, 1)' if allow_zero else '(0, 1)'}")
    return float(value)


def validate_protocol(value: Any) -> dict[str, Any]:
    protocol = _fields(value, {
        "schema_version", "task_id", "model_id", "dataset_id", "scorer_id",
        "sampling_protocol_id", "problem_source", "problem_ids",
        "draws_per_problem", "margin", "confidence",
    }, "protocol")
    if type(protocol["schema_version"]) is not int or protocol["schema_version"] != 1:
        raise ValidationError("protocol.schema_version must be 1")
    for key in ("task_id", "model_id", "dataset_id", "scorer_id", "sampling_protocol_id"):
        _identity(protocol[key], f"protocol.{key}")
    if protocol["problem_source"] not in ("independently_sampled_holdout", "diagnostic"):
        raise ValidationError("protocol.problem_source must declare independently_sampled_holdout or diagnostic")
    problem_ids = protocol["problem_ids"]
    if not isinstance(problem_ids, list) or not problem_ids:
        raise ValidationError("protocol.problem_ids must be a non-empty list")
    for problem_id in problem_ids:
        _identity(problem_id, "protocol.problem_ids entry")
    if len(set(problem_ids)) != len(problem_ids):
        raise ValidationError("protocol.problem_ids contains duplicates")
    _positive_int(protocol["draws_per_problem"], "protocol.draws_per_problem")
    _probability(protocol["margin"], "protocol.margin", allow_zero=True)
    _probability(protocol["confidence"], "protocol.confidence", allow_zero=False)
    return protocol


def protocol_sha256(protocol: dict[str, Any]) -> str:
    validate_protocol(protocol)
    canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _validate_run(value: Any, protocol: dict[str, Any], digest: str,
                  location: str) -> tuple[dict[str, Any], dict[str, int]]:
    run = _fields(value, {"schema_version", "protocol_sha256", "run_id",
                          "checkpoint_id", "execution", "sample_role", "problems"}, location)
    if type(run["schema_version"]) is not int or run["schema_version"] != 1:
        raise ValidationError(f"{location}.schema_version must be 1")
    if run["protocol_sha256"] != digest:
        raise ValidationError(f"{location}.protocol_sha256 differs from protocol")
    _identity(run["run_id"], f"{location}.run_id")
    _identity(run["checkpoint_id"], f"{location}.checkpoint_id")
    execution = _fields(run["execution"], {"precision", "hardware", "framework"},
                        f"{location}.execution")
    for key in ("precision", "hardware", "framework"):
        _identity(execution[key], f"{location}.execution.{key}")
    role = "heldout" if protocol["problem_source"] == "independently_sampled_holdout" else "diagnostic"
    if run["sample_role"] != role:
        raise ValidationError(f"{location}.sample_role must be {role} for this protocol")
    problems = run["problems"]
    if not isinstance(problems, list):
        raise ValidationError(f"{location}.problems must be a list")
    successes: dict[str, int] = {}
    for index, item in enumerate(problems):
        record = _fields(item, {"problem_id", "draws"}, f"{location}.problems[{index}]")
        problem_id = _identity(record["problem_id"], f"{location}.problems[{index}].problem_id")
        if problem_id in successes:
            raise ValidationError(f"{location} duplicates problem {problem_id}")
        draws = record["draws"]
        if not isinstance(draws, list) or len(draws) != protocol["draws_per_problem"]:
            raise ValidationError(f"{location} problem {problem_id} has wrong draw count")
        if any(type(draw) is not int or draw not in (0, 1) for draw in draws):
            raise ValidationError(f"{location} problem {problem_id} has non-binary correctness")
        successes[problem_id] = sum(draws)
    expected = set(protocol["problem_ids"])
    if set(successes) != expected:
        raise ValidationError(f"{location} problem set differs: missing={sorted(expected - set(successes))}, "
                              f"unexpected={sorted(set(successes) - expected)}")
    return run, successes


def assess(protocol_value: Any, baseline_value: Any, candidate_value: Any,
           *, expected_protocol_sha256: str | None = None) -> dict[str, Any]:
    """Compare paired per-problem rates; the problem is the independent unit."""
    protocol = validate_protocol(protocol_value)
    digest = protocol_sha256(protocol)
    digest_match_status = "not_provided"
    if expected_protocol_sha256 is not None:
        if (not isinstance(expected_protocol_sha256, str)
                or len(expected_protocol_sha256) != 64
                or any(char not in "0123456789abcdefABCDEF" for char in expected_protocol_sha256)):
            raise ValidationError("expected_protocol_sha256 must be 64 hexadecimal characters")
        if expected_protocol_sha256.lower() != digest:
            raise ValidationError("expected_protocol_sha256 differs from protocol")
        digest_match_status = "matched"
    baseline, baseline_successes = _validate_run(baseline_value, protocol, digest, "baseline")
    candidate, candidate_successes = _validate_run(candidate_value, protocol, digest, "candidate")
    if baseline["run_id"] == candidate["run_id"]:
        raise ValidationError("baseline and candidate need different run_id values")

    n = len(protocol["problem_ids"])
    draws = protocol["draws_per_problem"]
    baseline_numerator = sum(baseline_successes.values())
    candidate_numerator = sum(candidate_successes.values())
    difference_numerator = candidate_numerator - baseline_numerator
    denominator = n * draws
    mean_difference = difference_numerator / denominator
    result: dict[str, Any] = {
        "schema_version": 1,
        "task_id": protocol["task_id"],
        "model_id": protocol["model_id"],
        "protocol_sha256": digest,
        "expected_digest_match_status": digest_match_status,
        "prior_registration_verified": False,
        "sample_role": baseline["sample_role"],
        "evidence_level": ("protocol_declared_holdout_unverified" if baseline["sample_role"] == "heldout"
                           else "diagnostic_descriptive"),
        "baseline_run_id": baseline["run_id"],
        "candidate_run_id": candidate["run_id"],
        "baseline_checkpoint_id": baseline["checkpoint_id"],
        "candidate_checkpoint_id": candidate["checkpoint_id"],
        "baseline_execution": dict(baseline["execution"]),
        "candidate_execution": dict(candidate["execution"]),
        "problem_count": n,
        "draws_per_problem": draws,
        "baseline_correct_numerator": baseline_numerator,
        "candidate_correct_numerator": candidate_numerator,
        "difference_numerator": difference_numerator,
        "rate_denominator": denominator,
        "mean_paired_difference": mean_difference,
        "margin": protocol["margin"],
        "confidence": protocol["confidence"],
        "alpha": 1 - protocol["confidence"],
        "lower_bound": None,
        "upper_bound": None,
        "verdict": "descriptive_only",
        "promotion_authorized": False,
        "statistical_interpretation": "Any verdict is a statistical result conditional on the submitted protocol and its margin, not permission to promote or release a checkpoint.",
        "scope": "This measures only the supplied checkpoints on this task; it does not establish training-seed reliability or whole-model quality.",
        "unverified_claims": [
            "Genuine holdout origin and independent sampling of problems",
            "External acceptability of the chosen noninferiority margin",
            "Actual hardware, execution precision, and framework behind the declarations",
            "Authenticity of checkpoint identities and correctness labels",
            "Causal attribution of a quality difference to precision, hardware, or another execution setting",
            "Whether repeated draw array entries replay the same sample; the producer must check draw provenance",
        ],
    }
    if baseline["sample_role"] == "heldout":
        # Each problem-level candidate-minus-baseline rate lies in [-1, 1].
        # A two-sided union bound uses alpha/2 for each Hoeffding tail.
        alpha = 1 - protocol["confidence"]
        radius = math.sqrt(2 * math.log(2 / alpha) / n)
        lower = max(-1.0, mean_difference - radius)
        upper = min(1.0, mean_difference + radius)
        threshold = -protocol["margin"]
        result.update({
            "lower_bound": lower,
            "upper_bound": upper,
            "hoeffding_radius": radius,
            "bound_method": "Hoeffding for independent problem-level differences in [-1,1], alpha/2 per tail",
            "verdict": ("noninferior" if lower >= threshold else
                        "degradation" if upper < threshold else "inconclusive"),
            "inference_assumption": "Problem IDs are a frozen, independently sampled genuine holdout; the declaration is supplied, not verified by this tool. Repeated draws within a problem are not independent analysis units.",
        })
    else:
        result["inference_assumption"] = "Diagnostic samples provide descriptive rates only."
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-protocol-sha256",
                        help="optional externally fixed protocol digest; equality does not prove prior registration")
    parser.add_argument("protocol", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        result = assess(load_json(args.protocol), load_json(args.baseline), load_json(args.candidate),
                        expected_protocol_sha256=args.expected_protocol_sha256)
    except ValidationError as exc:
        print(f"paired_quality: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
