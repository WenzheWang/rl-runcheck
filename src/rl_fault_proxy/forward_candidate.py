"""Pure, conservative decision for one bounded forward-policy diagnostic round.

Receipts describe software MXFP8 materialized as BF16 on one TP1 worker.
This module does not launch work, extrapolate to PPO/native kernels, or maintain
history. A caller owns the exact baseline file bytes and supplies their SHA-256.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import struct
from typing import Any

from .contracts import ContractError, canonical_hash, load_json, nonempty, number, object_keys
from .worker_readback import inspect


_SHA = re.compile(r"[0-9a-f]{64}\Z")
_ATOL = 0.001
_LABELS = (("baseline", 0), ("repeat", 0), ("updated", 1))
_SCOPE = "real verl CUDA IPC value+scale named-buffer transport; BF16 materialization"
_RUNTIME_FIELDS = {"device", "torch", "transformers", "vllm"}
_CHECKPOINT_FILES = {"config.json", "model.safetensors"}
_SCRIPT_FIELDS = {"base_script_sha256", "stock_script_sha256", "matched_script_sha256"}
_PAGED_INTS = {"block_size", "fa_version", "num_splits"}
_NAME = re.compile(r"[A-Za-z0-9_.-]+\Z")
ProfileSource = dict | str | Path | None


def _digest(value: Any) -> str:
    return hashlib.sha256((json.dumps(value, sort_keys=True, ensure_ascii=False,
                                       allow_nan=False) + "\n").encode()).hexdigest()


def _valid_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA.fullmatch(value))


def _valid_name(value: Any) -> bool:
    return isinstance(value, str) and value not in {".", ".."} and bool(_NAME.fullmatch(value))


def _validate_paged_config(config: Any) -> None:
    object_keys(config, _PAGED_INTS | {"cache_strides", "scale"}, set(), "paged_config")
    for key in _PAGED_INTS:
        if type(config[key]) is not int or config[key] <= 0:
            raise ContractError(f"paged_config.{key}: expected positive integer")
    strides = config["cache_strides"]
    if not isinstance(strides, list) or len(strides) != 5 or any(type(x) is not int or x <= 0 for x in strides):
        raise ContractError("paged_config.cache_strides: expected five positive integers")
    number(config["scale"], "paged_config.scale")
    if config["scale"] <= 0:
        raise ContractError("paged_config.scale: expected positive number")


def load_profile(profile: ProfileSource) -> dict | None:
    """Validate a caller-selected profile. Receipts cannot supply a default."""
    if profile is None:
        return None
    if isinstance(profile, (str, Path)):
        profile = load_json(profile)
    else:
        profile = deepcopy(profile)
    object_keys(profile, _SCRIPT_FIELDS | {
        "schema_version", "scope", "runtime", "checkpoint_manifest", "operator_source_sha256",
        "paged_config", "stock_probe", "matched_probe",
    }, set(), "admission profile")
    if type(profile["schema_version"]) is not int or profile["schema_version"] != 1:
        raise ContractError("unsupported admission profile schema_version")
    if profile["scope"] != _SCOPE:
        raise ContractError("unsupported admission profile scope")
    runtime = profile["runtime"]
    object_keys(runtime, _RUNTIME_FIELDS, set(), "profile.runtime")
    for key in _RUNTIME_FIELDS:
        nonempty(runtime[key], f"profile.runtime.{key}")
    manifest = profile["checkpoint_manifest"]
    object_keys(manifest, _CHECKPOINT_FILES, set(), "profile.checkpoint_manifest")
    if not all(_valid_sha(value) for value in manifest.values()):
        raise ContractError("profile.checkpoint_manifest: expected SHA-256 values")
    for key in _SCRIPT_FIELDS:
        if not _valid_sha(profile[key]):
            raise ContractError(f"profile.{key}: expected SHA-256")
    if profile["stock_script_sha256"] == profile["matched_script_sha256"]:
        raise ContractError("profile: stock and matched collector hashes must differ")
    operators = profile["operator_source_sha256"]
    if not isinstance(operators, dict) or not operators or any(
            not _valid_name(name) or not _valid_sha(sha) for name, sha in operators.items()):
        raise ContractError("profile.operator_source_sha256: expected source basenames mapped to SHA-256 values")
    _validate_paged_config(profile["paged_config"])
    if not all(_valid_name(profile[key]) for key in ("stock_probe", "matched_probe")):
        raise ContractError("profile: expected stock and matched probe basenames")
    if profile["stock_probe"] == profile["matched_probe"]:
        raise ContractError("profile: stock and matched probe names must differ")
    return profile


def _rows(receipt: dict) -> list[dict] | None:
    rows = receipt.get("epochs")
    if not isinstance(rows, list) or len(rows) != 3 or any(
            not isinstance(row, dict) or (row.get("label"), row.get("epoch")) != tag
            for row, tag in zip(rows, _LABELS)):
        return None
    return rows


def _known_stock_source(receipt: Any, profile: dict) -> bool:
    if not isinstance(receipt, dict):
        return False
    runtime = receipt.get("runtime")
    return (type(receipt.get("schema")) is int and receipt["schema"] == 1 and
            receipt.get("scope") == profile["scope"] and
            isinstance(runtime, dict) and
            all(runtime.get(key) == val for key, val in profile["runtime"].items()) and
            receipt.get("checkpoint_manifest") == profile["checkpoint_manifest"] and
            receipt.get("script_sha256") == profile["stock_script_sha256"] and
            receipt.get("base_script_sha256") == profile["base_script_sha256"])


def _scope_fields(*, profile_sha256: str, checkpoint_manifest: dict, runtime: dict,
                  stock_script_sha256: str, base_script_sha256: str, transport: str) -> str:
    """One scope identity for a full stock receipt or an admitted preflight."""
    return _digest({"schema": 2, "profile_sha256": profile_sha256,
                    "checkpoint_manifest": checkpoint_manifest, "runtime": runtime,
                    "probe_script_sha256": stock_script_sha256,
                    "base_script_sha256": base_script_sha256,
                    "transport": transport, "precision": "software E4M3FN/E8M0 to BF16",
                    "parallelism": "TP1", "frozen_atol": _ATOL})


def _scope(receipt: dict, profile_sha256: str) -> str | None:
    rows = _rows(receipt)
    if rows is None:
        return None
    payloads = [row.get("sender_payload") for row in rows]
    if not all(isinstance(payload, dict) and payload.get("axis") == 1 and
               payload.get("group") == 32 and payload.get("value_format") == "E4M3FN" and
               payload.get("scale_format") == "E8M0" for payload in payloads):
        return None
    # A strategy may be prioritized on another prompt with the same probe;
    # comparison/adoption still requires identical prompt and policy receipts.
    return _scope_fields(profile_sha256=profile_sha256,
                         checkpoint_manifest=receipt["checkpoint_manifest"],
                         runtime=receipt["runtime"],
                         stock_script_sha256=receipt["script_sha256"],
                         base_script_sha256=receipt["base_script_sha256"],
                         transport=receipt["scope"])


def preflight_scope(receipt: dict, profile: dict | None) -> tuple[str | None, str]:
    """Admit a pre-collect observation to the exact historical stock scope."""
    if profile is None:
        return None, "preflight requires an explicit admission profile"
    if not isinstance(receipt, dict) or set(receipt) != {
            "schema_version", "phase", "runtime", "checkpoint_manifest", "scope",
            "base_script_sha256", "collector", "planned_contract"}:
        return None, "preflight receipt has missing or unexpected fields"
    if type(receipt["schema_version"]) is not int or receipt["schema_version"] != 1 or receipt["phase"] != "before_collect":
        return None, "preflight schema or phase is unsupported"
    collector = receipt["collector"]
    if not isinstance(collector, dict) or set(collector) != {"kind", "script_sha256"}:
        return None, "preflight collector identity is incomplete"
    kind = collector["kind"]
    if kind not in ("stock", "matched") or collector["script_sha256"] != profile[f"{kind}_script_sha256"]:
        return None, "preflight collector identity differs from profile"
    planned = receipt["planned_contract"]
    if not isinstance(planned, dict) or type(planned.get("axis")) is not int or type(planned.get("group")) is not int or planned != {
            "axis": 1, "group": 32, "value_format": "E4M3FN", "scale_format": "E8M0",
            "materialization": "BF16", "parallelism": "TP1"}:
        return None, "preflight planned transport, precision or TP differs from supported scope"
    if (receipt["runtime"] != profile["runtime"] or
            receipt["checkpoint_manifest"] != profile["checkpoint_manifest"] or
            receipt["scope"] != profile["scope"] or
            receipt["base_script_sha256"] != profile["base_script_sha256"]):
        return None, "preflight observed runtime, checkpoint, transport or base collector differs from profile"
    return _scope_fields(profile_sha256=canonical_hash(profile),
                         checkpoint_manifest=receipt["checkpoint_manifest"],
                         runtime=receipt["runtime"],
                         stock_script_sha256=profile["stock_script_sha256"],
                         base_script_sha256=receipt["base_script_sha256"],
                         transport=receipt["scope"]), "admitted exact preflight scope"


def _metrics(audit: dict) -> dict:
    epochs = audit.get("numeric_parity", {}).get("epochs", [])
    tracks = [item.get("tracks", {}).get(name, {}) for item in epochs
              for name in ("quantized_fixed_prefill", "quantized_greedy_decode")]
    count = sum(t.get("count", 0) for t in tracks)
    known = len(tracks) == 6 and all(t.get("status") in ("within_atol", "over_atol") for t in tracks)
    return {"tokens": count, "expected_tokens": 48,
            "over_atol_count": sum(t.get("over_atol_count", 0) for t in tracks) if known else None,
            "max_abs": max((t.get("max_abs", 0) for t in tracks), default=None) if known else None,
            "atol": _ATOL, "complete": known and count == 48}


def _score_vectors(receipt: dict) -> list[tuple[list, list]]:
    return [(row["actor_sender_decoded_raw_teacher_forced"], row["rollout_raw_prefill_teacher_forced"])
            for row in receipt["epochs"]] + [
            (row["actor_sender_decoded_on_rollout_decode"], row["rollout_decode"]["raw_selected_logprobs"])
            for row in receipt["epochs"]]


def _same_policy(baseline: dict, candidate: dict) -> str | None:
    for key in ("schema", "checkpoint_manifest", "runtime", "fixture_sha256",
                "trajectory", "prompt_token_ids", "response_token_ids", "prefix_sha256",
                "fixed_positions", "base_script_sha256", "scope"):
        if baseline.get(key) != candidate.get(key):
            return key
    b_rows, c_rows = _rows(baseline), _rows(candidate)
    if b_rows is None or c_rows is None:
        return "epochs"
    for i, (before, after) in enumerate(zip(b_rows, c_rows)):
        # The transport checker validates each process-local transaction ID.
        for key in ("sender_policy", "sender_decoded_bf16", "sender_payload"):
            if key == "sender_payload":
                fields = ("axis", "epoch", "group", "scale_format", "value_format",
                          "shape", "values_sha256", "scales_sha256")
                if not isinstance(after.get(key), dict) or any(
                        before[key].get(f) != after[key].get(f) for f in fields):
                    return f"epochs/{i}/{key}"
            elif before.get(key) != after.get(key):
                return f"epochs/{i}/{key}"
        if not isinstance(after.get("receiver"), dict) or before["receiver"].get("effective") != after["receiver"].get("effective"):
            return f"epochs/{i}/receiver/effective"
    if b_rows[1].get("optimizer_next_epoch") != c_rows[1].get("optimizer_next_epoch"):
        return "epochs/1/optimizer_next_epoch"
    return None


def _fresh_calls(receipt: dict) -> bool:
    meta = receipt.get("matched_forward", {})
    calls = meta.get("fresh_actor_forward_calls") if isinstance(meta, dict) else None
    if not isinstance(calls, list) or len(calls) != 9:
        return False
    prompt = receipt["prompt_token_ids"]
    fixed = receipt["response_token_ids"]
    rows = receipt["epochs"]
    for i, row in enumerate(rows):
        generated = row["rollout_decode"]["token_ids"]
        for j, (tokens, scores) in enumerate((
                (fixed, row["actor_original_bf16_raw_teacher_forced"]),
                (fixed, row["actor_sender_decoded_raw_teacher_forced"]),
                (generated, row["actor_sender_decoded_on_rollout_decode"]))):
            call = calls[3 * i + j]
            if not isinstance(call, dict) or call.get("prefix_length") != len(prompt) or call.get("response_length") != 8:
                return False
            # The archived helper hashes canonical token JSON and raw native
            # float32 selected tensor bytes; no asserted digest is trusted.
            try:
                selected = struct.pack(f"<{len(scores)}f", *scores)
            except (OverflowError, struct.error, TypeError, ValueError):
                return False
            if call.get("input_sha256") != _digest(prompt + tokens) or call.get("selected_sha256") != hashlib.sha256(selected).hexdigest():
                return False
    return True


def _candidate_source(receipt: dict, baseline_sha256: str, profile: dict) -> str | None:
    if type(receipt.get("schema")) is not int or receipt["schema"] != 1:
        return "schema"
    link = receipt.get("stock_digest_comparison", {})
    if not isinstance(link, dict) or link.get("stock_report_sha256") != baseline_sha256:
        return "stock_report_sha256"
    meta = receipt.get("matched_forward", {})
    if not isinstance(meta, dict) or meta.get("kind") != "archived_qwen2_shared_forward_on_fresh_hf_actor":
        return "matched_forward/kind"
    if meta.get("operator_source_sha256") != profile["operator_source_sha256"]:
        return "matched_forward/operator_source_sha256_or_paged_config"
    config = meta.get("paged_config")
    try:
        _validate_paged_config(config)
    except ContractError:
        return "matched_forward/operator_source_sha256_or_paged_config"
    if config != profile["paged_config"]:
        return "matched_forward/operator_source_sha256_or_paged_config"
    if (receipt.get("script_sha256") != profile["matched_script_sha256"] or
            receipt.get("base_script_sha256") != profile["base_script_sha256"]):
        return "matched_forward/script_sha256"
    if not _valid_sha(receipt.get("underlying_ipc_report_sha256")):
        return "underlying_ipc_report_sha256"
    if meta.get("actor_model") != "HF AutoModelForCausalLM, own checkpoint and sender-decoded master" or meta.get("scorer") != "archived native_score, vLLM BI log_softmax and gather":
        return "matched_forward/actor_model_or_scorer"
    if meta.get("optimizer_path") != "stock unpatched HF forward and controlled SGD step" or meta.get("batch_invariant") is not True:
        return "matched_forward/optimizer_or_batch"
    return None


def decide(baseline: dict, baseline_sha256: str, candidate: dict | None = None,
           *, profile: ProfileSource = None) -> dict:
    """Choose a diagnostic next step from immutable receipts; never run GPU work."""
    result = {"decision": "inspect_evidence", "next_action": "use_original_workflow",
              "reason": "missing or unsupported stock evidence", "baseline_metrics": None,
              "candidate_metrics": None, "evidence": {"automatic_gpu_runs": 0}, "scope_sha256": None}
    profile = load_profile(profile)
    if profile is not None:
        profile_sha256 = canonical_hash(profile)
        result["evidence"]["profile_sha256"] = profile_sha256
    if not isinstance(baseline, dict) or not _valid_sha(baseline_sha256):
        return result
    if profile is None:
        result["reason"] = "worker receipt requires an explicit admission profile"
        return result
    # A foreign receipt cannot establish a fault in this probe's transport.
    # Keep this check before auditing missing or malformed transport fields.
    if not _known_stock_source(baseline, profile):
        result["reason"] = ("worker receipt does not match the registered checkpoint, runtime and probe. "
                            "Read the scheduler status, last confirmed stage and stored outputs first.")
        return result
    result["next_action"] = "inspect_receipt"
    result["scope_sha256"] = _scope(baseline, profile_sha256)
    base = inspect(baseline)
    result["baseline_metrics"] = _metrics(base)
    result["evidence"].update({"baseline_integrity": base["status"],
                                "baseline_numeric": base["numeric_parity_status"],
                                "baseline_tokens": result["baseline_metrics"]["tokens"]})
    if base["status"] == "fault":
        finding = next((x for x in base["findings"] if x["status"] == "fault"), None)
        boundary = {key: finding[key] for key in ("status", "boundary", "path") if key in finding} if finding else base["earliest_boundary"]
        result.update(decision="repair_integrity", next_action="repair_boundary",
                      reason=f"first integrity fault: {boundary['boundary']} {boundary['path']}")
        result["evidence"]["first_boundary"] = boundary
        return result
    if base["status"] != "healthy" or result["scope_sha256"] is None or not result["baseline_metrics"]["complete"]:
        result["reason"] = "stock integrity, numeric binding, or supported IPC scope is incomplete"
        return result
    if result["baseline_metrics"]["over_atol_count"] == 0:
        result.update(decision="keep_default", next_action="none",
                      reason="intact stock IPC receipt is within frozen tolerance")
        return result
    if candidate is None:
        result.update(decision="request_matched_replay", next_action="request_matched_replay",
                      reason="intact stock IPC receipt exceeds frozen tolerance")
        return result
    if not isinstance(candidate, dict):
        result["reason"] = "candidate receipt is invalid"
        return result
    mismatch = _same_policy(baseline, candidate)
    if mismatch is not None:
        result["reason"] = f"candidate policy lineage differs at {mismatch}"
        return result
    mismatch = _candidate_source(candidate, baseline_sha256, profile)
    if mismatch is not None:
        result["reason"] = f"candidate replay metadata is unverified at {mismatch}"
        return result
    cand = inspect(candidate)
    result["candidate_metrics"] = _metrics(cand)
    result["evidence"].update({"candidate_integrity": cand["status"],
                                "candidate_numeric": cand["numeric_parity_status"],
                                "candidate_tokens": result["candidate_metrics"]["tokens"]})
    if cand["status"] == "fault":
        finding = next((x for x in cand["findings"] if x["status"] == "fault"), None)
        boundary = {key: finding[key] for key in ("status", "boundary", "path") if key in finding} if finding else cand["earliest_boundary"]
        result.update(decision="repair_integrity", next_action="repair_boundary",
                      reason=f"first candidate integrity fault: {boundary['boundary']} {boundary['path']}")
        result["evidence"]["first_boundary"] = boundary
        return result
    if cand["status"] != "healthy" or not result["candidate_metrics"]["complete"]:
        result["reason"] = "candidate audit or numeric binding is incomplete"
        return result
    if not _fresh_calls(candidate):
        result["reason"] = "candidate replay metadata is unverified at matched_forward/fresh_actor_forward_calls"
        return result
    challenger = result["candidate_metrics"]
    # Strict improvement on identical fixed answers; greedy tracks may choose
    # different generated sequences and are only checked within each arm.
    fixed_b = [abs(a - b) for a, b in _score_vectors(baseline)[:3] for a, b in zip(a, b)]
    fixed_c = [abs(a - b) for a, b in _score_vectors(candidate)[:3] for a, b in zip(a, b)]
    result["evidence"].update({"fixed_tokens": len(fixed_c),
                                "baseline_fixed_max_abs": max(fixed_b),
                                "candidate_fixed_max_abs": max(fixed_c)})
    improved = (len(fixed_b) == len(fixed_c) == 24 and
                max(fixed_c) < max(fixed_b) and sum(fixed_c) < sum(fixed_b))
    if challenger["over_atol_count"] == 0 and improved:
        result.update(decision="adopt_for_diagnostics", next_action="use_matched_forward_for_diagnostics",
                      reason="same policy, healthy replay, all 48 tokens within tolerance and strict fixed-answer improvement")
    else:
        result.update(decision="keep_default", next_action="reassess_diagnostic_strategy",
                      reason="comparable candidate loses; stock remains over frozen tolerance, so baseline is not an accuracy pass")
    return result
