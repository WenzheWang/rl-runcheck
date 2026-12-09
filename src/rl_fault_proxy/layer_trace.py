"""Audit a frozen, positionwise prefill/decode/actor layer trace receipt."""

from __future__ import annotations

import math
import re
from typing import Any

from .contracts import ContractError, canonical_hash, nonempty, number, object_keys, string_list

PAIRS = ("prefill_decode", "prefill_actor", "decode_actor")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_CONTROL_KEYS = {"stage", "position", "changed_variable", "shared_input_max_abs",
                 "observed_output_max_abs", "replayed_output_max_abs",
                 "prefill_replay_residual", "decode_replay_residual"}


def _version(value: Any, where: str) -> None:
    if type(value) is not int or value != 1:
        raise ContractError(f"{where}: expected schema_version 1")


def _hash(value: Any, where: str) -> None:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ContractError(f"{where}: expected lowercase SHA-256")


def _spec(spec: Any) -> None:
    object_keys(spec, {"schema_version", "checkpoint_sha256", "trajectory_sha256",
                       "positions", "stages", "absolute_tolerance"}, set(), "spec")
    _version(spec["schema_version"], "spec")
    for name in ("checkpoint_sha256", "trajectory_sha256"):
        _hash(spec[name], f"spec.{name}")
    if type(spec["positions"]) is not int or spec["positions"] <= 0:
        raise ContractError("spec.positions: expected positive integer")
    string_list(spec["stages"], "spec.stages")
    if not spec["stages"]:
        raise ContractError("spec.stages: expected nonempty list")
    number(spec["absolute_tolerance"], "spec.absolute_tolerance", nonnegative=True)


def _evidence(evidence: Any, spec: dict) -> dict[str, list[list[float]]]:
    object_keys(evidence, {"schema_version", "spec_sha256", "pairs", "controls"}, set(), "evidence")
    _version(evidence["schema_version"], "evidence")
    _hash(evidence["spec_sha256"], "evidence.spec_sha256")
    if evidence["spec_sha256"] != canonical_hash(spec):
        raise ContractError("evidence.spec_sha256 differs from frozen spec")
    object_keys(evidence["pairs"], set(PAIRS), set(), "evidence.pairs")
    values: dict[str, list[list[float]]] = {}
    for pair in PAIRS:
        rows = evidence["pairs"][pair]
        if not isinstance(rows, list) or len(rows) != len(spec["stages"]):
            raise ContractError(f"evidence.pairs.{pair}: expected every ordered stage")
        values[pair] = []
        for index, row in enumerate(rows):
            where = f"evidence.pairs.{pair}[{index}]"
            object_keys(row, {"stage", "position_max_abs"}, set(), where)
            if row["stage"] != spec["stages"][index]:
                raise ContractError(f"{where}.stage: differs from frozen order")
            deltas = row["position_max_abs"]
            if not isinstance(deltas, list) or len(deltas) != spec["positions"]:
                raise ContractError(f"{where}.position_max_abs: expected {spec['positions']} positions")
            for delta in deltas:
                number(delta, f"{where}.position_max_abs", nonnegative=True)
            values[pair].append(deltas)
    return values


def audit(spec: dict, evidence: dict) -> dict:
    """Classify recorded differences; a replay control supports only its bound position."""
    _spec(spec)
    values = _evidence(evidence, spec)
    tolerance = spec["absolute_tolerance"]
    stages = spec["stages"]
    controls = evidence["controls"]
    if not isinstance(controls, list):
        raise ContractError("evidence.controls: expected list")
    assessments = []
    seen = set()
    for index, row in enumerate(controls):
        where = f"evidence.controls[{index}]"
        object_keys(row, _CONTROL_KEYS, set(), where)
        stage = row["stage"]
        if not isinstance(stage, str) or stage not in stages:
            raise ContractError(f"{where}.stage: unknown stage")
        position = row["position"]
        if type(position) is not int or not 0 <= position < spec["positions"]:
            raise ContractError(f"{where}.position: outside frozen trajectory")
        nonempty(row["changed_variable"], f"{where}.changed_variable")
        identity = (stage, position)
        if identity in seen:
            raise ContractError(f"{where}: duplicate stage and position control")
        seen.add(identity)
        for field in _CONTROL_KEYS - {"stage", "position", "changed_variable"}:
            number(row[field], f"{where}.{field}", nonnegative=True)
        stage_index = stages.index(stage)
        observed = values["prefill_decode"][stage_index][position]
        declared = row["observed_output_max_abs"]
        if not math.isclose(declared, observed, rel_tol=1e-12, abs_tol=1e-15):
            raise ContractError(f"{where}.observed_output_max_abs: differs from paired trace")
        earlier_aligned = all(values["prefill_decode"][before][position] <= tolerance
                              for before in range(stage_index))
        prefill_residual = row["prefill_replay_residual"]
        decode_residual = row["decode_replay_residual"]
        residual = max(prefill_residual, decode_residual)
        replayed = row["replayed_output_max_abs"]
        replay_consistent = abs(replayed - declared) <= prefill_residual + decode_residual
        reproduced = (earlier_aligned and row["shared_input_max_abs"] == 0
                      and observed > tolerance and replayed > tolerance and residual <= tolerance
                      and replay_consistent)
        reasons = []
        if not earlier_aligned:
            reasons.append("earlier prefill_decode divergence at position")
        if row["shared_input_max_abs"] != 0:
            reasons.append("shared input differs")
        if observed <= tolerance:
            reasons.append("observed output within tolerance")
        if replayed <= tolerance:
            reasons.append("replayed output within tolerance")
        if residual > tolerance:
            reasons.append("replay residual exceeds tolerance")
        if not replay_consistent:
            reasons.append("replayed output differs from observed output")
        assessments.append({**row, "status": "reproduced" if reproduced else "inconclusive", "reasons": reasons})

    pair_results = {}
    divergent = False
    for pair in PAIRS:
        first = None
        by_position = [None] * spec["positions"]
        for index, deltas in enumerate(values[pair]):
            positions = [position for position, delta in enumerate(deltas) if delta > tolerance]
            if positions and first is None:
                first = {"stage": stages[index], "positions": positions,
                         "max_abs": max(deltas[position] for position in positions)}
                divergent = True
            for position in positions:
                if by_position[position] is None:
                    by_position[position] = {"stage": stages[index], "max_abs": deltas[position]}
        pair_results[pair] = {"first_divergence": first, "first_divergence_by_position": by_position}
    status = ("aligned" if not divergent else
              "divergence_reproduced" if any(row["status"] == "reproduced" for row in assessments)
              else "divergence_unresolved")
    return {"schema_version": 1, "spec_sha256": evidence["spec_sha256"],
            "status": status, "pairs": pair_results, "controls": assessments}
