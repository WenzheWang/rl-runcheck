"""Versioned JSON contracts. Values describe evidence, never inferred hardware support."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

MODES = {"F", "R", "S", "L"}
EXPOSURES = {"optimizer_updates", "generated_tokens", "wall_time_s"}
TRANSFORMS = {"expert_prune", "layer_prune", "quantize", "lora", "sft", "distill"}


class ContractError(ValueError):
    """Malformed, inconsistent, or unsupported contract."""


def object_keys(value: Any, required: set[str], optional: set[str], where: str) -> None:
    if not isinstance(value, dict):
        raise ContractError(f"{where}: expected object")
    missing, extra = required - value.keys(), value.keys() - required - optional
    if missing or extra:
        raise ContractError(f"{where}: missing={sorted(missing)}, unknown={sorted(extra)}")


def nonempty(value: Any, where: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{where}: expected nonempty string")


def number(value: Any, where: str, *, nonnegative: bool = False) -> None:
    try:
        finite = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ContractError(f"{where}: expected finite number")
    if nonnegative and value < 0:
        raise ContractError(f"{where}: expected nonnegative number")


def string_list(value: Any, where: str) -> None:
    if not isinstance(value, list):
        raise ContractError(f"{where}: expected list")
    for item in value:
        nonempty(item, where)
    if len(set(value)) != len(value):
        raise ContractError(f"{where}: duplicate entries")


def exposure(value: Any, where: str) -> None:
    object_keys(value, set(), EXPOSURES, where)
    for key, val in value.items():
        number(val, f"{where}.{key}", nonnegative=True)
        if key != "wall_time_s" and not float(val).is_integer():
            raise ContractError(f"{where}.{key}: expected integer count")


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def parse_json(data: str | bytes, source: str = "<input>") -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ContractError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(data, object_pairs_hook=unique,
                           parse_constant=lambda val: (_ for _ in ()).throw(
                               ContractError(f"nonstandard JSON constant: {val}")))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ContractError(f"{source}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError("top-level JSON must be an object")
    return value


def load_json(path: str | Path) -> dict:
    try:
        return parse_json(Path(path).read_bytes(), str(path))
    except OSError as exc:
        raise ContractError(f"{path}: {exc}") from exc


def load_json_with_sha256(path: Path) -> tuple[dict, str]:
    """Hash the same file bytes that are parsed, including the original whitespace."""
    data = path.read_bytes()
    return parse_json(data, str(path)), hashlib.sha256(data).hexdigest()


def validate_manifest(m: dict) -> dict:
    object_keys(m, {"schema_version", "run_id", "backend", "model", "proxy", "evaluation", "cases"}, {"event_contract"}, "manifest")
    if type(m["schema_version"]) is not int or m["schema_version"] != 1:
        raise ContractError("unsupported manifest schema_version")
    nonempty(m["run_id"], "run_id")
    if not isinstance(m["backend"], str) or m["backend"] not in ("mock", "import"):
        raise ContractError("backend must be mock or import; real framework execution is not implemented")
    object_keys(m["model"], {"id", "revision"}, set(), "model")
    for key in ("id", "revision"):
        nonempty(m["model"][key], f"model.{key}")
    object_keys(m["proxy"], {"id", "update_scope", "transforms", "mapping_id"}, set(), "proxy")
    for key in ("id", "mapping_id"):
        nonempty(m["proxy"][key], f"proxy.{key}")
    if not isinstance(m["proxy"]["update_scope"], str) or m["proxy"]["update_scope"] not in ("full_parameter", "adapter_only"):
        raise ContractError("proxy.update_scope must be full_parameter or adapter_only")
    transforms = m["proxy"]["transforms"]
    if not isinstance(transforms, list):
        raise ContractError("proxy.transforms: expected list")
    for transform in transforms:
        object_keys(transform, {"kind", "parameters"}, set(), "transform")
        if not isinstance(transform["kind"], str) or transform["kind"] not in TRANSFORMS or not isinstance(transform["parameters"], dict):
            raise ContractError("invalid transformation kind or parameters")
    if any(t["kind"] == "lora" for t in transforms) and m["proxy"]["update_scope"] == "full_parameter":
        raise ContractError("LoRA recipe must declare adapter_only; full-backbone update coverage is unavailable")
    object_keys(m["evaluation"], {"dataset_id", "split", "oracle_id", "checker_version"}, set(), "evaluation")
    for key, val in m["evaluation"].items():
        nonempty(val, f"evaluation.{key}")
    if m["evaluation"]["split"] not in ("development", "heldout"):
        raise ContractError("evaluation.split must be development or heldout")
    if not isinstance(m["cases"], list) or not m["cases"]:
        raise ContractError("cases must be a nonempty list")
    ids = []
    for case in m["cases"]:
        object_keys(case, {"id", "mode", "requires_conditions", "requires_capabilities", "min_exposure", "checks"}, set(), "case")
        nonempty(case["id"], "case.id")
        ids.append(case["id"])
        if not isinstance(case["mode"], str) or case["mode"] not in MODES:
            raise ContractError("invalid case mode")
        for key in ("requires_conditions", "requires_capabilities"):
            string_list(case[key], f"case.{key}")
        exposure(case["min_exposure"], "case.min_exposure")
        if not isinstance(case["checks"], list) or not case["checks"]:
            raise ContractError("case.checks must be nonempty")
        metrics = []
        for check in case["checks"]:
            object_keys(check, {"metric"}, {"min", "max"}, "check")
            nonempty(check["metric"], "check.metric")
            metrics.append(check["metric"])
            if not ({"min", "max"} & check.keys()):
                raise ContractError("check requires min and/or max")
            for key in ("min", "max"):
                if key in check:
                    number(check[key], f"check.{key}")
            if "min" in check and "max" in check and check["min"] > check["max"]:
                raise ContractError("check.min exceeds max")
        if len(set(metrics)) != len(metrics):
            raise ContractError("duplicate metric checks")
    if len(set(ids)) != len(ids):
        raise ContractError("duplicate case IDs")
    if "event_contract" in m:
        from .event_contracts import validate_execution_contract
        validate_execution_contract(m["event_contract"])
    canonical_hash(m)  # Reject non-JSON values inside opaque transform parameters too.
    return m


def validate_evidence(e: dict) -> dict:
    object_keys(e, {"schema_version", "run_id", "manifest_sha256", "origin", "producer", "cases"}, set(), "evidence")
    if type(e["schema_version"]) is not int or e["schema_version"] != 1:
        raise ContractError("unsupported evidence schema_version")
    for key in ("run_id", "manifest_sha256", "producer"):
        nonempty(e[key], f"evidence.{key}")
    if not isinstance(e["origin"], str) or e["origin"] not in ("synthetic", "imported"):
        raise ContractError("evidence.origin must be synthetic or imported")
    if not isinstance(e["cases"], dict):
        raise ContractError("evidence.cases must be an object")
    for case_id, record in e["cases"].items():
        nonempty(case_id, "evidence case ID")
        object_keys(record, {"mode", "activated_conditions", "capabilities", "exposure", "metrics", "mapping_valid", "skipped"}, set(), f"evidence.{case_id}")
        if not isinstance(record["mode"], str) or record["mode"] not in MODES:
            raise ContractError("invalid evidence mode")
        for key in ("activated_conditions", "capabilities"):
            string_list(record[key], f"evidence.{key}")
        for key in ("mapping_valid", "skipped"):
            if type(record[key]) is not bool:
                raise ContractError(f"evidence.{key}: expected boolean")
        exposure(record["exposure"], "evidence.exposure")
        if not isinstance(record["metrics"], dict):
            raise ContractError("evidence.metrics must be an object")
        for metric, values in record["metrics"].items():
            nonempty(metric, "metric name")
            if not isinstance(values, list):
                raise ContractError("metric observations must be lists")
            # Null explicitly represents missing data. Nonfinite strings are not numbers.
            for value in values:
                if value is not None:
                    number(value, f"metric.{metric}")
    return e
