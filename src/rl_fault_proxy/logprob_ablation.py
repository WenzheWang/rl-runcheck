"""CPU audit of paired, position-aligned log-probability ablation observations.

The caller supplies the observations and their hashes. This module checks their
shape and arithmetic; it cannot establish that a native run produced them.
"""

from __future__ import annotations

import math
import re

from .contracts import ContractError, number, object_keys

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_ARMS = ("stock", "projection", "rmsnorm", "both")
_PAIRS = ("prefill_minus_actor", "decode_minus_actor")
_METRICS = ("prefill_actor", "decode_actor", "decode_prefill")
_REPEAT_LIMIT = 0.00002


def _finite(value: float, where: str) -> float:
    number(value, where)
    return float(value)


def _summary(values: list[float], where: str) -> dict:
    magnitudes = [abs(value) for value in values]
    maximum = _finite(max(magnitudes), f"{where}.max_abs")
    try:
        mean = math.fsum(magnitudes) / len(values)
    except OverflowError as exc:
        raise ContractError(f"{where}.mean_abs: arithmetic overflow") from exc
    mean = _finite(mean, f"{where}.mean_abs")
    return {"signed_deltas": values, "max_abs": maximum, "mean_abs": mean}


def audit(observations: dict) -> dict:
    """Summarize four matched arms and their two-factor reduction interaction.

    A positive reduction means an arm lowered absolute disagreement in the
    compared pair. A negative interaction means the joint reduction fell short of the
    sum of the isolated reductions. Signed shifts retain direction separately.
    """
    object_keys(observations,
                {"schema_version", "checkpoint_sha256", "trajectory_sha256",
                 "repeat_max_abs", "arms"}, set(), "observations")
    if type(observations["schema_version"]) is not int or observations["schema_version"] != 1:
        raise ContractError("observations.schema_version: expected 1")
    for field in ("checkpoint_sha256", "trajectory_sha256"):
        digest = observations[field]
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ContractError(f"observations.{field}: expected lowercase SHA-256")
    number(observations["repeat_max_abs"], "observations.repeat_max_abs", nonnegative=True)
    if observations["repeat_max_abs"] > _REPEAT_LIMIT:
        raise ContractError("observations.repeat_max_abs: stale A/A control exceeds 0.00002")

    arms = observations["arms"]
    object_keys(arms, set(_ARMS), set(), "observations.arms")
    length: int | None = None
    metrics: dict[str, dict[str, dict]] = {}
    for arm in _ARMS:
        row = arms[arm]
        object_keys(row, set(_PAIRS), set(), f"observations.arms.{arm}")
        pair_values: dict[str, list[float]] = {}
        for pair in _PAIRS:
            values = row[pair]
            where = f"observations.arms.{arm}.{pair}"
            if not isinstance(values, list) or not values:
                raise ContractError(f"{where}: expected nonempty list")
            if length is None:
                length = len(values)
            elif len(values) != length:
                raise ContractError(f"{where}: response positions do not match")
            pair_values[pair] = [_finite(value, f"{where}[{index}]")
                                 for index, value in enumerate(values)]
        prefill = pair_values["prefill_minus_actor"]
        decode = pair_values["decode_minus_actor"]
        decode_prefill = [_finite(d - p, f"observations.arms.{arm}.decode_prefill[{i}]")
                          for i, (p, d) in enumerate(zip(prefill, decode))]
        metrics[arm] = {
            "prefill_actor": _summary(prefill, f"{arm}.prefill_actor"),
            "decode_actor": _summary(decode, f"{arm}.decode_actor"),
            "decode_prefill": _summary(decode_prefill, f"{arm}.decode_prefill"),
        }

    comparisons: dict[str, dict] = {}
    for metric in _METRICS:
        stock = metrics["stock"][metric]
        reductions: dict[str, dict[str, float]] = {}
        for arm in _ARMS[1:]:
            candidate = metrics[arm][metric]
            reductions[arm] = {
                aggregate: _finite(stock[aggregate] - candidate[aggregate],
                                   f"{metric}.{arm}.{aggregate}_reduction")
                for aggregate in ("max_abs", "mean_abs")
            }
        interaction = {
            aggregate: _finite(reductions["both"][aggregate]
                               - reductions["projection"][aggregate]
                               - reductions["rmsnorm"][aggregate],
                               f"{metric}.interaction.{aggregate}")
            for aggregate in ("max_abs", "mean_abs")
        }
        shifts = {
            arm: [_finite(value - baseline, f"{metric}.{arm}.signed_shift[{i}]")
                  for i, (baseline, value) in enumerate(zip(
                      stock["signed_deltas"], metrics[arm][metric]["signed_deltas"]))]
            for arm in _ARMS[1:]
        }
        signed_interaction = [
            _finite(joint - projection - rmsnorm,
                    f"{metric}.signed_interaction[{i}]")
            for i, (joint, projection, rmsnorm) in enumerate(zip(
                shifts["both"], shifts["projection"], shifts["rmsnorm"]))
        ]
        comparisons[metric] = {
            "reductions": reductions,
            "interaction_reduction": interaction,
            "signed_shifts_from_stock": shifts,
            "signed_interaction": signed_interaction,
        }

    return {
        "schema_version": 1,
        "checkpoint_sha256": observations["checkpoint_sha256"],
        "trajectory_sha256": observations["trajectory_sha256"],
        "repeat_max_abs": float(observations["repeat_max_abs"]),
        "position_count": length,
        "arms": metrics,
        "comparisons": comparisons,
    }
