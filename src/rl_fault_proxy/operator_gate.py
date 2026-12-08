"""Paired operator numerical gate; never a substitute for RL quality/performance."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any

from .contracts import ContractError, canonical_hash, nonempty, object_keys, parse_json


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _positive_int(value: Any, where: str) -> int:
    if type(value) is not int or value < 1:
        raise ContractError(f"{where}: expected positive integer")
    return value


def _real(value: Any, where: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ContractError(f"{where}: expected finite real")
    return float(value)


def _tensor(value: Any, where: str) -> dict:
    object_keys(value, {"shape", "values"}, set(), where)
    shape = value["shape"]
    if not isinstance(shape, list) or not shape:
        raise ContractError(f"{where}.shape: expected nonempty list")
    elements = 1
    for dim in shape:
        elements *= _positive_int(dim, f"{where}.shape")
        if elements > 1_000_000:
            raise ContractError(f"{where}: tensor too large for JSON gate")
    if not isinstance(value["values"], list) or len(value["values"]) != elements:
        raise ContractError(f"{where}.values: count differs from shape")
    return {"shape": shape, "values": [_real(item, f"{where}.values") for item in value["values"]]}


def _input(value: Any, where: str) -> dict:
    object_keys(value, {"sha256", "shape", "dtype", "layout", "requires_grad"}, set(), where)
    for key in ("sha256", "dtype", "layout"):
        nonempty(value[key], f"{where}.{key}")
    if not isinstance(value["shape"], list) or not value["shape"]:
        raise ContractError(f"{where}.shape: expected nonempty list")
    for dim in value["shape"]:
        _positive_int(dim, f"{where}.shape")
    if type(value["requires_grad"]) is not bool:
        raise ContractError(f"{where}.requires_grad: expected boolean")
    return value


def _side(value: Any, where: str, input_sha256: str, gradients: set[str]) -> dict:
    object_keys(value, {"input_sha256", "forward", "gradients"}, set(), where)
    if value["input_sha256"] != input_sha256:
        raise ContractError(f"{where}: input identity mismatch")
    forward = _tensor(value["forward"], f"{where}.forward")
    if not isinstance(value["gradients"], dict) or set(value["gradients"]) != gradients:
        raise ContractError(f"{where}.gradients: must exactly cover required input gradients")
    grads = {name: _tensor(tensor, f"{where}.gradients.{name}") for name, tensor in value["gradients"].items()}
    return {"forward": forward, "gradients": grads}


def _compare(left: dict, right: dict, atol: float, rtol: float) -> dict:
    if left["shape"] != right["shape"]:
        raise ContractError("oracle/candidate tensor shapes differ")
    fails = []
    max_abs = 0.0
    for index, (ref, got) in enumerate(zip(left["values"], right["values"])):
        delta = abs(got - ref)
        threshold = atol + rtol * abs(ref)
        max_abs = max(max_abs, delta)
        if delta > threshold:
            fails.append({"index": index, "oracle": ref, "candidate": got,
                          "abs_error": delta, "allowed": threshold})
    return {"elements": len(left["values"]), "failures": len(fails),
            "first_failure": fails[0] if fails else None, "max_abs_error": max_abs}


def evaluate_operator(spec: dict) -> dict:
    """Validate frozen input identities and compare all forward/backward values."""
    object_keys(spec, {"schema_version", "operator", "role", "source", "cases"},
                {"atol", "rtol", "dispatch"}, "spec")
    if type(spec["schema_version"]) is not int or spec["schema_version"] != 1:
        raise ContractError("spec.schema_version: expected 1")
    nonempty(spec["operator"], "operator")
    if spec["role"] not in ("actor", "rollout"):
        raise ContractError("role: expected actor or rollout")
    if spec["source"] not in ("cpu_example", "target_observed"):
        raise ContractError("source: expected cpu_example or target_observed")
    atol = _real(spec.get("atol", 1e-5), "atol")
    rtol = _real(spec.get("rtol", 1e-5), "rtol")
    if atol < 0 or rtol < 0:
        raise ContractError("atol/rtol must be nonnegative")
    dispatch = spec.get("dispatch")
    if spec["source"] == "target_observed":
        object_keys(dispatch, {"backend", "trace_sha256", "observed_operator"}, set(), "dispatch")
        for key in ("backend", "trace_sha256", "observed_operator"):
            nonempty(dispatch[key], f"dispatch.{key}")
        if not _SHA256.fullmatch(dispatch["trace_sha256"]):
            raise ContractError("dispatch.trace_sha256: expected lowercase SHA-256")
        if dispatch["backend"] == "cpu" or dispatch["observed_operator"] != spec["operator"]:
            raise ContractError("target dispatch must identify observed non-CPU operator")
    elif dispatch is not None:
        raise ContractError("cpu_example must not claim target dispatch")
    cases = spec["cases"]
    if not isinstance(cases, list) or not cases or len(cases) > 128:
        raise ContractError("cases: expected 1..128 cases")
    seen, tags_seen, results = set(), set(), []
    for case in cases:
        object_keys(case, {"id", "stage", "tags", "inputs", "input_sha256", "oracle", "candidate"}, set(), "case")
        nonempty(case["id"], "case.id")
        if case["id"] in seen:
            raise ContractError("duplicate case ID")
        seen.add(case["id"])
        if case["stage"] not in ("forward", "forward_backward"):
            raise ContractError("case.stage: expected forward or forward_backward")
        if spec["role"] == "actor" and case["stage"] != "forward_backward":
            raise ContractError("actor cases require forward_backward stage")
        if spec["role"] == "rollout" and case["stage"] != "forward":
            raise ContractError("rollout cases require forward stage")
        if not isinstance(case["tags"], list) or not case["tags"] or any(type(t) is not str or not t.strip() for t in case["tags"]):
            raise ContractError("case.tags: expected nonempty string list")
        tags_seen.update(case["tags"])
        if not isinstance(case["inputs"], dict) or not case["inputs"]:
            raise ContractError("case.inputs: expected named input tensors")
        for name, value in case["inputs"].items():
            nonempty(name, "input name")
            _input(value, f"case.inputs.{name}")
        if case["input_sha256"] != canonical_hash(case["inputs"]):
            raise ContractError("case.input_sha256 does not match frozen input descriptors")
        needed = {name for name, value in case["inputs"].items() if value["requires_grad"]}
        if spec["role"] == "actor" and not needed:
            raise ContractError("actor case requires at least one input gradient")
        if spec["role"] == "rollout" and needed:
            raise ContractError("rollout forward-only case cannot require gradients")
        oracle = _side(case["oracle"], "oracle", case["input_sha256"], needed)
        candidate = _side(case["candidate"], "candidate", case["input_sha256"], needed)
        comparisons = {"forward": _compare(oracle["forward"], candidate["forward"], atol, rtol)}
        for name in sorted(needed):
            if oracle["gradients"][name]["shape"] != case["inputs"][name]["shape"] or candidate["gradients"][name]["shape"] != case["inputs"][name]["shape"]:
                raise ContractError(f"gradient {name} shape differs from input")
            comparisons[f"gradient:{name}"] = _compare(oracle["gradients"][name], candidate["gradients"][name], atol, rtol)
        results.append({"id": case["id"], "input_sha256": case["input_sha256"], "tags": case["tags"],
                        "comparisons": comparisons,
                        "passed": all(item["failures"] == 0 for item in comparisons.values())})
    if spec["role"] == "actor" and not {"masked", "boundary"}.issubset(tags_seen):
        raise ContractError("actor suite requires masked and boundary cases")
    try:
        digest = canonical_hash(spec)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ContractError(f"spec: invalid JSON value: {exc}") from exc
    passed = all(case["passed"] for case in results)
    return {"schema_version": 1, "operator": spec["operator"], "role": spec["role"],
            "source": spec["source"], "spec_sha256": digest, "atol": atol, "rtol": rtol,
            "status": "numerical_pass" if passed else "numerical_fail", "cases": results,
            "target_dispatch_declared": spec["source"] == "target_observed",
            "target_dispatch_observed": False,
            "target_trace_bytes_verified": False,
            "input_tensor_bytes_verified": False,
            "promotion": "requires_full_rl_quality_performance_and_target_trace"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate_operator(parse_json(args.spec.read_bytes(), str(args.spec))), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
