"""Evidence-bounded RL surrogate layout and budget planning (no device execution)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .contracts import ContractError, canonical_hash, nonempty, object_keys, parse_json

ROLES = {"actor", "rollout", "ref", "reward", "critic"}
MEMORY = {"model", "optimizer", "kv", "communication", "activation", "margin", "ep_buffer", "backward"}
COMPARE = ("model.architecture", "model.hidden_size", "model.layers", "model.attention_heads",
           "model.kv_heads", "model.experts", "model.shared_experts", "model.router_top_k",
           "recipe.tokenizer", "recipe.data", "recipe.reward", "recipe.grpo_group_size",
           "recipe.actor_precision", "recipe.rollout_precision", "recipe.context_length")


def _number(value: Any, where: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ContractError(f"{where}: expected finite {'positive' if positive else 'nonnegative'} number")
    return float(value)


def _integer(value: Any, where: str) -> int:
    if type(value) is not int or value < 1:
        raise ContractError(f"{where}: expected positive integer")
    return value


def _get(value: dict, path: str) -> Any:
    current: Any = value
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _role(value: dict, where: str) -> dict:
    object_keys(value, {"name", "pool", "tp", "pp", "cp", "dp", "ep", "ep_scope", "memory_gib"},
                {"phase_peak_gib", "kv_heads_replicated"}, where)
    if value["name"] not in ROLES:
        raise ContractError(f"{where}.name: unknown role")
    nonempty(value["pool"], f"{where}.pool")
    if type(value.get("kv_heads_replicated", False)) is not bool:
        raise ContractError(f"{where}.kv_heads_replicated: expected boolean")
    dims = {key: _integer(value[key], f"{where}.{key}") for key in ("tp", "pp", "cp", "dp", "ep")}
    if value["ep_scope"] != "within_dp" or dims["dp"] % dims["ep"]:
        raise ContractError(f"{where}: EP must be a divisor of DP with ep_scope=within_dp")
    mem = value["memory_gib"]
    if not isinstance(mem, dict) or set(mem) != MEMORY:
        raise ContractError(f"{where}.memory_gib: requires model, optimizer, kv, communication, activation, margin, ep_buffer, backward")
    parts = {key: _number(mem[key], f"{where}.memory_gib.{key}") for key in MEMORY}
    phase = value.get("phase_peak_gib")
    if phase is not None:
        if not isinstance(phase, dict) or not phase:
            raise ContractError(f"{where}.phase_peak_gib: expected nonempty object")
        for key, amount in phase.items():
            nonempty(key, f"{where}.phase_peak_gib phase")
            _number(amount, f"{where}.phase_peak_gib.{key}")
    return {"name": value["name"], "pool": value["pool"], "ep_scope": value["ep_scope"], **dims,
            "rank_count": dims["tp"] * dims["pp"] * dims["cp"] * dims["dp"],
            "rank_peak_gib": sum(parts.values()), "memory_gib": parts,
            "phase_peak_gib": phase, "kv_heads_replicated": value.get("kv_heads_replicated", False)}


def _moon_ep(value: dict | None, target: dict, hardware: dict, roles: list[dict]) -> list[str]:
    if value is None:
        return []
    object_keys(value, {"implementation", "capability_evidence", "redundant_buffer_gib", "backward_supported"},
                {"feature_role"}, "moon_ep")
    if value["implementation"] not in ("cuda", "npu_rfc", "npu_verified"):
        raise ContractError("moon_ep.implementation: expected cuda, npu_rfc, or npu_verified")
    _number(value["redundant_buffer_gib"], "moon_ep.redundant_buffer_gib")
    if type(value["backward_supported"]) is not bool:
        raise ContractError("moon_ep.backward_supported: expected boolean")
    reasons = []
    feature_role = value.get("feature_role")
    if feature_role is None:
        reasons.append("moon_ep_feature_role_unknown")
        affected = roles
    elif not isinstance(feature_role, str) or feature_role not in ROLES:
        raise ContractError("moon_ep.feature_role: unknown role")
    else:
        affected = [role for role in roles if role["name"] == feature_role]
        if not affected:
            reasons.append("moon_ep_feature_role_missing")
    experts = _get(target, "model.experts")
    if type(experts) is not int or experts <= 1:
        reasons.append("moon_ep_requires_moe_target")
    if not any(role["ep"] > 1 for role in affected):
        reasons.append("moon_ep_requires_ep_gt_one")
    if value["implementation"] == "npu_rfc":
        reasons.append("npu_rfc_is_not_native_capability")
    if value["implementation"] == "cuda" and hardware["backend"] != "cuda":
        reasons.append("cuda_implementation_backend_mismatch")
    if value["implementation"] == "npu_verified" and hardware["backend"] != "ascend_npu":
        reasons.append("npu_implementation_backend_mismatch")
    if not isinstance(value["capability_evidence"], str) or not value["capability_evidence"].strip():
        reasons.append("moon_ep_capability_evidence_missing")
    if not value["backward_supported"]:
        for role in affected:
            if role["name"] in ("actor", "critic"):
                reasons.append(f"moon_ep_{role['name']}_backward_unverified")
    if value["redundant_buffer_gib"] <= 0:
        reasons.append("moon_ep_redundant_buffer_unaccounted")
    elif any(role["ep"] > 1 and role["memory_gib"]["ep_buffer"] < value["redundant_buffer_gib"] for role in affected):
        reasons.append("moon_ep_redundant_buffer_underestimated")
    return reasons


def plan_layout(spec: dict) -> dict:
    """Classify shape/recipe transfer and rank, HBM, and device feasibility.

    A feasible estimate still requires startup and target-device fault checks.
    """
    object_keys(spec, {"schema_version", "task_id", "target", "surrogate", "hardware", "candidates"},
                {"triggers"}, "spec")
    if type(spec["schema_version"]) is not int or spec["schema_version"] != 1:
        raise ContractError("spec.schema_version: expected 1")
    nonempty(spec["task_id"], "task_id")
    for side in ("target", "surrogate"):
        object_keys(spec[side], {"model", "recipe"}, set(), side)
        if not isinstance(spec[side]["model"], dict) or not isinstance(spec[side]["recipe"], dict):
            raise ContractError(f"{side}: model and recipe must be objects")
        for key in ("hidden_size", "layers", "attention_heads", "kv_heads", "experts", "shared_experts", "router_top_k"):
            if key in spec[side]["model"]:
                if key == "shared_experts":
                    value = spec[side]["model"][key]
                    if type(value) is not int or value < 0:
                        raise ContractError(f"{side}.model.{key}: expected nonnegative integer")
                else:
                    _integer(spec[side]["model"][key], f"{side}.model.{key}")
        if "parameter_count" in spec[side]["model"]:
            _integer(spec[side]["model"]["parameter_count"], f"{side}.model.parameter_count")
        for key in ("grpo_group_size", "context_length"):
            if key in spec[side]["recipe"]:
                _integer(spec[side]["recipe"][key], f"{side}.recipe.{key}")
        model = spec[side]["model"]
        if all(key in model for key in ("hidden_size", "attention_heads")) and \
                model["hidden_size"] % model["attention_heads"]:
            raise ContractError(f"{side}.model: hidden_size must divide evenly into attention_heads")
        if all(key in model for key in ("attention_heads", "kv_heads")) and \
                model["attention_heads"] % model["kv_heads"]:
            raise ContractError(f"{side}.model: attention_heads must be a multiple of kv_heads")
        if all(key in model for key in ("experts", "router_top_k")) and \
                model["router_top_k"] > model["experts"]:
            raise ContractError(f"{side}.model: router_top_k exceeds routed experts")
    hardware = spec["hardware"]
    object_keys(hardware, {"backend", "devices", "hbm_gib_per_device"}, set(), "hardware")
    nonempty(hardware["backend"], "hardware.backend")
    devices = _integer(hardware["devices"], "hardware.devices")
    hbm = _number(hardware["hbm_gib_per_device"], "hardware.hbm_gib_per_device", positive=True)
    triggers = spec.get("triggers", [])
    if not isinstance(triggers, list):
        raise ContractError("triggers: expected list")
    trigger_map = {}
    for trigger in triggers:
        object_keys(trigger, {"path", "portability", "reason"}, set(), "trigger")
        nonempty(trigger["path"], "trigger.path")
        nonempty(trigger["reason"], "trigger.reason")
        if trigger["portability"] not in ("exact", "portable") or trigger["path"] in trigger_map:
            raise ContractError("trigger: invalid portability or duplicate path")
        trigger_map[trigger["path"]] = trigger
    paths = tuple(dict.fromkeys((*COMPARE, *trigger_map)))
    alignment = []
    for path in paths:
        left, right = _get(spec["target"], path), _get(spec["surrogate"], path)
        portability = trigger_map.get(path, {}).get("portability", "review")
        state = "unknown" if left is None or right is None else "match" if left == right else "different"
        alignment.append({"path": path, "target": left, "surrogate": right,
                          "state": state, "portability": portability,
                          "trigger_reason": trigger_map.get(path, {}).get("reason")})
    if not isinstance(spec["candidates"], list) or not spec["candidates"] or len(spec["candidates"]) > 64:
        raise ContractError("candidates: expected 1..64 entries")
    candidates, ids = [], set()
    for candidate in spec["candidates"]:
        object_keys(candidate, {"id", "mode", "roles"}, {"moon_ep"}, "candidate")
        nonempty(candidate["id"], "candidate.id")
        if candidate["id"] in ids:
            raise ContractError("duplicate candidate ID")
        ids.add(candidate["id"])
        if candidate["mode"] not in ("colocate", "disagg"):
            raise ContractError("candidate.mode: expected colocate or disagg")
        if not isinstance(candidate["roles"], list) or not candidate["roles"]:
            raise ContractError("candidate.roles: expected nonempty list")
        roles = [_role(role, "role") for role in candidate["roles"]]
        if len({role["name"] for role in roles}) != len(roles):
            raise ContractError("candidate: duplicate role")
        reasons = _moon_ep(candidate.get("moon_ep"), spec["target"], hardware, roles)
        if hardware["backend"] not in ("cuda", "ascend_npu"):
            reasons.append("backend_capability_unknown")
        local_models = _get(spec["target"], "recipe.local_models")
        if not isinstance(local_models, dict) or any(k not in local_models or type(local_models[k]) is not bool for k in ("ref", "reward")):
            reasons.append("ref_reward_local_model_ownership_unknown")
        else:
            for name in ("ref", "reward"):
                if local_models[name] and name not in {role["name"] for role in roles}:
                    reasons.append(f"local_{name}_model_role_missing")
        if "actor" not in {role["name"] for role in roles} or "rollout" not in {role["name"] for role in roles}:
            reasons.append("actor_and_rollout_roles_required")
        if _get(spec["target"], "recipe.algorithm") == "ppo" and "critic" not in {role["name"] for role in roles}:
            reasons.append("ppo_critic_role_missing")
        surrogate_model = spec["surrogate"]["model"]
        context_length = _get(spec["surrogate"], "recipe.context_length")
        parameter_count = surrogate_model.get("parameter_count")
        precision_bytes = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8": 1}
        weight_lower_bounds = {}
        for role in roles:
            tp, ep, cp = role["tp"], role["ep"], role["cp"]
            if role["name"] in ("actor", "rollout"):
                precision = _get(spec["surrogate"],
                                 "recipe.actor_precision" if role["name"] == "actor" else "recipe.rollout_precision")
                if parameter_count is None or not isinstance(precision, str) or precision not in precision_bytes:
                    weight_lower_bounds[role["name"]] = None
                else:
                    # A backend-independent optimistic floor allows full sharding.
                    # Dense, expert, or KV replication can increase actual rank ownership.
                    try:
                        floor = parameter_count * precision_bytes[precision] / (role["rank_count"] * 2**30)
                    except OverflowError as exc:
                        raise ContractError("surrogate.model.parameter_count: weight floor is not finite") from exc
                    weight_lower_bounds[role["name"]] = floor
                    if role["memory_gib"]["model"] < floor:
                        reasons.append(f"{role['name']}_model_memory_below_weight_floor")
            if tp > 1:
                for key in ("hidden_size", "attention_heads", "kv_heads"):
                    value = surrogate_model.get(key)
                    if value is None:
                        reasons.append(f"{role['name']}_{key}_tp_shape_unknown")
                    elif value % tp and not (key == "kv_heads" and role["kv_heads_replicated"] and tp % value == 0):
                        reasons.append(f"{role['name']}_{key}_tp_not_divisible")
            if ep > 1:
                experts = surrogate_model.get("experts")
                if experts is None:
                    reasons.append(f"{role['name']}_expert_ep_shape_unknown")
                elif experts % ep:
                    reasons.append(f"{role['name']}_experts_ep_not_divisible")
            if cp > 1:
                if context_length is None:
                    reasons.append(f"{role['name']}_context_cp_shape_unknown")
                elif context_length % cp:
                    reasons.append(f"{role['name']}_context_cp_not_divisible")
        pools = {}
        for role in roles:
            pools.setdefault(role["pool"], []).append(role)
        if candidate["mode"] == "colocate" and len(pools) != 1:
            reasons.append("colocate_requires_one_shared_pool")
        if candidate["mode"] == "disagg" and len(pools) != len(roles):
            reasons.append("disagg_requires_independent_role_pools")
        pool_results = []
        for name, members in sorted(pools.items()):
            counts = {member["rank_count"] for member in members}
            if len(counts) > 1:
                reasons.append(f"pool_{name}_rank_grid_mismatch")
            rank_count = max(counts)
            # A colocated rank retains every local role's memory simultaneously.
            peak = sum(member["rank_peak_gib"] for member in members)
            if all(member["phase_peak_gib"] is not None for member in members):
                phases = set().union(*(member["phase_peak_gib"] for member in members))
                if all(set(member["phase_peak_gib"]) == phases for member in members):
                    staged = max(sum(member["phase_peak_gib"][phase] for member in members) for phase in phases)
                    peak = max(peak, staged)
                else:
                    reasons.append(f"pool_{name}_phase_coverage_mismatch")
            if peak > hbm:
                reasons.append(f"pool_{name}_rank_hbm_exceeded")
            pool_results.append({"pool": name, "devices": rank_count, "rank_peak_gib": peak,
                                 "hbm_gib_per_device": hbm})
        device_total = sum(pool["devices"] for pool in pool_results)
        if device_total > devices:
            reasons.append("device_budget_exceeded")
        if any(item["state"] == "different" and item["portability"] == "exact" for item in alignment):
            reasons.append("exact_trigger_not_preserved")
        if any(item["state"] == "unknown" and item["portability"] == "exact" for item in alignment):
            reasons.append("exact_trigger_unknown")
        status = "within_estimated_budget" if not reasons else "filtered"
        candidates.append({"id": candidate["id"], "mode": candidate["mode"], "status": status,
                           "reasons": sorted(set(reasons)), "devices": device_total, "pools": pool_results,
                           "weight_model_lower_bound_gib": weight_lower_bounds,
                           "backend_partition_support": "unknown_not_executed" if any(
                               role[key] > 1 for role in roles for key in ("tp", "pp", "cp", "ep")) else "not_required",
                           "roles": [{key: role[key] for key in ("name", "tp", "pp", "cp", "dp", "ep", "ep_scope") if key in role}
                                     | {"rank_count": role["rank_count"]} for role in roles]})
    candidates.sort(key=lambda item: (item["status"] != "within_estimated_budget", item["devices"],
                                      max(pool["rank_peak_gib"] for pool in item["pools"]), item["id"]))
    try:
        spec_hash = canonical_hash(spec)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ContractError(f"spec: invalid JSON value: {exc}") from exc
    return {"schema_version": 1, "task_id": spec["task_id"], "spec_sha256": spec_hash,
            "alignment": alignment, "candidates": candidates,
            "budget_feasible_candidates": [c["id"] for c in candidates if c["status"] == "within_estimated_budget"],
            "stage_advice": ["check exact fault triggers and recipe parity",
                             "run one-rank import and forward/backward smoke",
                             "verify allocation, HBM peak, rollout/ref/reward ownership and first sync",
                             "repeat fault trigger on target device before promotion"],
            "readiness": "estimate_only_not_executed"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    args = parser.parse_args()
    print(json.dumps(plan_layout(parse_json(args.spec.read_bytes(), str(args.spec))), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
