"""Audit two sealed RL-Kernel result archives without runtime dependencies."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re

from .contracts import parse_json


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _number(value: object, label: str, *, positive: bool = False) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {label}") from exc
    _require(math.isfinite(result) and (result > 0 if positive else result >= 0), f"invalid {label}")
    return result


def _integer(value: object, label: str, *, positive: bool = False) -> int:
    _require(isinstance(value, int) and not isinstance(value, bool) and
             (value > 0 if positive else value >= 0), f"invalid {label}")
    return value


def _rows(raw: bytes) -> list[dict[str, str]]:
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
        _require(reader.fieldnames is not None and len(reader.fieldnames) == len(set(reader.fieldnames)), "invalid CSV header")
        rows = list(reader)
        _require(all(None not in row and all(v is not None for v in row.values()) for row in rows), "ragged CSV")
        return rows
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("invalid CSV") from exc


def _steps(rows: list[dict[str, str]], expected: int, key: str, label: str) -> list[dict[str, str]]:
    _require(len(rows) == expected, f"{label} row count")
    try:
        indices = [int(row[key]) for row in rows]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid {label} step") from exc
    _require(indices == list(range(expected)), f"{label} steps must be 0..N-1 in order")
    return rows


def _close(a: float, b: float, label: str) -> None:
    _require(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-7), f"{label} disagreement")


def _cuda(rows: list[dict[str, str]], runs: list[dict[str, str]], spec: dict) -> dict:
    _require(len(runs) == 2 and {r.get("group") for r in runs} == {"G10", "G11"}, "CUDA run cohorts")
    by_group = {r["group"]: r for r in runs}
    identities = ("phase", "seed", "rollout_seed", "num_rollout", "prompt_data_sha256")
    for key in identities:
        _require(by_group["G10"].get(key) == by_group["G11"].get(key), f"CUDA {key} mismatch")
    _require(by_group["G10"].get("prompt_data_sha256") and re.fullmatch(r"[0-9a-fA-F]{64}", by_group["G10"]["prompt_data_sha256"]) is not None, "invalid prompt hash")
    groups = {}
    for group, route in (("G10", "P/P"), ("G11", "R/R")):
        run = by_group[group]
        _require(int(run["num_rollout"]) == spec["expected_steps"] and int(run["rounds_observed"]) == spec["expected_steps"], "CUDA run step count")
        own = [r for r in rows if r.get("group") == group]
        _steps(own, spec["expected_steps"], "step", group)
        _require(all(r.get("run_id") == run.get("run_id") and r.get("phase") == run.get("phase") and r.get("seed") == run.get("seed") and r.get("rollout_seed") == run.get("rollout_seed") and r.get("operator_case") == route for r in own), f"{group} identity or route mismatch")
        mismatch = 0
        elements = 0
        weighted = 0.0
        maximum = 0.0
        times = []
        rewards = []
        for r in own:
            m = _number(r["mismatch_count"], "mismatch_count")
            e = _number(r["active_token_count"], "active_token_count", positive=True)
            _require(m.is_integer() and e.is_integer() and m <= e, "invalid CUDA counts")
            mismatch += int(m)
            elements += int(e)
            weighted += _number(r["mean_abs_dlogp"], "mean_abs_dlogp") * e
            maximum = max(maximum, _number(r["max_abs_dlogp"], "max_abs_dlogp"))
            times.append(_number(r["step_time"], "step_time", positive=True))
            rewards.append(float(r["raw_reward"]))
        _require(all(math.isfinite(x) for x in rewards), "invalid reward")
        groups[group.lower()] = {"route": route, "steps": len(own), "mismatch_count": mismatch,
                                 "element_count": elements, "max_abs_diff": maximum,
                                 "mean_abs_diff_token_weighted": weighted / elements,
                                 "mean_step_time_s": sum(times) / len(times),
                                 "raw_reward_mean_descriptive": sum(rewards) / len(rewards),
                                 "dispatch": {"upstream_validated": group == "G11" and run.get("validation_passed") == "True" and run.get("cudagraph_passed") == "True",
                                              "raw_operator_trace": "unavailable", "fallback_count": None}}
    _require(len(rows) == spec["expected_steps"] * 2, "unexpected CUDA cohorts")
    _require(groups["g11"]["mismatch_count"] == 0 and groups["g11"]["max_abs_diff"] == 0, "strict CUDA outcome")
    _require(groups["g11"]["dispatch"]["upstream_validated"], "strict CUDA validation")
    revisions = ("rl_kernel_revision", "vime_revision")
    identical = all(by_group["G10"].get(k) and by_group["G10"][k] == by_group["G11"].get(k) for k in revisions)
    return {"groups": groups, "performance_comparison_eligible": False,
            "performance_reason": ("CUDA archive does not establish matched full-step conditions" if identical
                                   else "component revisions differ or were not recorded"),
            "quality_claim": "descriptive only", "generic_promotion": False}


def _rocm(rows: list[dict[str, str]], validation: dict, spec: dict) -> dict:
    _steps(rows, spec["expected_steps"], "log_step_index", "ROCm")
    _require([int(r["step"]) for r in rows] == list(range(1, spec["expected_steps"] + 1)), "ROCm display steps")
    common = validation["common"]
    _require(common["steps"] == spec["expected_steps"] and common["frozen_inputs_equal"] is True and common["frozen_sources_equal"] is True, "ROCm shared inputs/sources")
    groups = {}
    for group, arm, route in (("g10", "g10_pp", "P/P"), ("g11", "g11_rr", "R/R")):
        v = validation[arm]
        _require(v["frozen_sources_match"] is True and v["launcher_returncode"] == 0 and v["sample_count"] == spec["expected_steps"] * spec["samples_per_step"], f"{group} validation identity")
        mismatch = sum(_number(r[f"{group}_mismatch_count"], "mismatch_count") for r in rows) * spec["samples_per_step"]
        elements = sum(_number(r[f"{group}_raw_train_train_current_rollout_logprob_numel"], "element_count", positive=True) for r in rows) * spec["samples_per_step"]
        _require(mismatch.is_integer() and elements.is_integer() and mismatch <= elements, "invalid ROCm counts")
        vm = _integer(v["mismatch_count"], "validation mismatch")
        ve = _integer(v["element_count"], "validation elements", positive=True)
        _close(mismatch, vm, "mismatch total")
        _close(elements, ve, "element total")
        maximum = max(_number(r[f"{group}_max_abs_diff"], "max_abs_diff") for r in rows)
        vmax = _number(v["max_abs_diff"], "validation max_abs_diff")
        _require(vmax + 1e-9 >= maximum, "validation maximum below step mean maximum")
        times = [_number(r[f"{group}_step_time_s"], "step_time", positive=True) for r in rows]
        lengths = [_number(r[f"{group}_response_len_mean_tokens"], "response length", positive=True) for r in rows]
        rewards = [float(r[f"{group}_raw_rollout_raw_reward"]) for r in rows]
        _require(all(math.isfinite(x) for x in rewards), "invalid reward")
        groups[group] = {"route": route, "steps": len(rows), "mismatch_count": vm,
                         "element_count": ve, "max_abs_diff_validation": vmax,
                         "max_reported_step_abs_diff": maximum,
                         "mean_step_time_s": sum(times) / len(times),
                         "pooled_tokens_per_gpu_s_after_step_0": sum(lengths[1:]) * spec["samples_per_step"] / (sum(times[1:]) * spec["gpu_count"]),
                         "raw_reward_mean_descriptive": sum(rewards) / len(rewards),
                         "dispatch": {"upstream_validated": group == "g11" and v["validation_passed"] is True and v["torch_equal"] is True and vm == 0 and vmax == 0,
                                      "raw_operator_trace": "unavailable", "fallback_count": None}}
    _require(groups["g11"]["dispatch"]["upstream_validated"], "strict ROCm outcome")
    g10, g11 = groups["g10"], groups["g11"]
    timing_change = (g11["mean_step_time_s"] / g10["mean_step_time_s"] - 1) * 100
    throughput = "pooled_tokens_per_gpu_s_after_step_0"
    throughput_change = (g11[throughput] / g10[throughput] - 1) * 100
    return {"groups": groups, "performance_comparison_eligible": False,
            "archived_timing_comparison": "descriptive",
            "performance_reason": "shared frozen inputs and sources; token-normalized pooled throughput, output lengths may differ",
            "mean_step_time_change_pct": timing_change, "pooled_throughput_change_pct": throughput_change,
            "same_token_workload": False, "quality_claim": "descriptive only", "generic_promotion": False}


def audit(rounds: bytes, validation: bytes, spec: dict) -> dict:
    """Verify content pins and recompute bounded claims from sealed archive bytes."""
    _require(isinstance(rounds, bytes) and isinstance(validation, bytes) and isinstance(spec, dict), "invalid input types")
    keys = {"schema_version", "archive", "source_commit", "rounds_sha256", "validation_sha256", "expected_steps", "gpu_count", "samples_per_step"}
    _require(set(spec) == keys and type(spec["schema_version"]) is int and spec["schema_version"] == 1
             and spec["archive"] in ("h100-convergence", "mi300x-pr396"), "invalid spec")
    _require(isinstance(spec["source_commit"], str) and re.fullmatch(r"[0-9a-fA-F]{40}", spec["source_commit"]) is not None, "invalid source commit")
    for field, raw in (("rounds_sha256", rounds), ("validation_sha256", validation)):
        _require(isinstance(spec[field], str) and re.fullmatch(r"[0-9a-fA-F]{64}", spec[field]) is not None, f"invalid {field}")
        _require(hashlib.sha256(raw).hexdigest() == spec[field].lower(), f"{field} mismatch")
    for field in ("expected_steps", "gpu_count", "samples_per_step"):
        _integer(spec[field], field, positive=True)
    _require(spec["expected_steps"] > 1, "at least two steps are required")
    _require(spec["gpu_count"] == 8, "the supported upstream archives use eight GPUs")
    rows = _rows(rounds)
    try:
        evidence = _cuda(rows, _rows(validation), spec) if spec["archive"] == "h100-convergence" else _rocm(rows, parse_json(validation), spec)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("invalid archive schema") from exc
    return {"schema_version": 1, "archive": spec["archive"], "source_commit": spec["source_commit"],
            "source_authority": "caller-pinned commit and content hashes; values recomputed from supplied bytes",
            "rounds_sha256": spec["rounds_sha256"].lower(), "validation_sha256": spec["validation_sha256"].lower(), **evidence}
