# SPDX-License-Identifier: Apache-2.0
"""Verify the captured BF16 reload and export an optional Difference Packet v2."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


SHA = re.compile(r"[0-9a-f]{64}")
BOUNDARY = "actor_to_rollout.weight_reload"


def require(condition, description):
    if not condition:
        raise ValueError(description)


def sha(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def scores(values, length):
    return isinstance(values, list) and len(values) == length and all(
        type(value) in (int, float) and math.isfinite(value) for value in values
    )


def check_row(row, length):
    require(type(row["publication"]) is int and row["publication"] > 0, "bad publication")
    require(type(row["policy_version"]) is int and row["policy_version"] > 0, "bad policy version")
    require(sha(row["actor_sha256"]) and sha(row["sent_sha256"]), "missing source digest")
    worker_states = [row[key] for key in ("before", "after", "after_forward")]
    for state in worker_states:
        require(state["dtype"] == "bfloat16" and sha(state["sha256"]), "invalid BF16 readback")
        require(type(state["worker_pid"]) is int and state["worker_pid"] > 0, "invalid worker PID")
        require(isinstance(state["shape"], list) and len(state["shape"]) == 2 and
                all(type(dimension) is int and dimension > 0 for dimension in state["shape"]),
                "invalid parameter shape")
        require(state["worker_pid"] == row["after"]["worker_pid"] and
                state["shape"] == row["after"]["shape"], "inconsistent worker or parameter")
    require(row["after"] == row["after_forward"], "readback changed while scoring")
    require(scores(row["logprob"]["actor"], length) and
            scores(row["logprob"]["rollout"], length), "unbound or nonfinite logprobs")
    intended, sent, observed = row["actor_sha256"], row["sent_sha256"], row["after"]["sha256"]
    if observed == intended and sent == intended:
        return "aligned_weight"
    if sent != intended and observed == sent:
        return "stale_publication" if observed == row["before"]["sha256"] else "wrong_publication"
    if sent == intended and observed != intended:
        return "worker_readback_mismatch"
    return "multiple_mismatches"


def check(receipt):
    require(receipt["schema"] == "bf16-rollout-reload/v1" and
            receipt["transport"] == "verl_bucketed_cuda_ipc" and type(receipt["tp"]) is int and
            receipt["tp"] == 1, "unsupported receipt scope")
    require(sha(receipt["config_sha256"]) and sha_revision(receipt["model_revision"]),
            "missing model identity")
    require(re.fullmatch(r"model\.layers\.[0-9]+\.mlp\.down_proj\.weight", receipt["parameter"]),
            "unsupported parameter")
    for key in ("prompt_ids", "response_ids"):
        require(isinstance(receipt[key], list) and receipt[key] and
                all(type(token) is int and token >= 0 for token in receipt[key]),
                "missing fixed token sequence")
    length = len(receipt["response_ids"])
    records = receipt["records"]
    require([row["case"] for row in records] == ["healthy", "fault", "repaired"], "unexpected matrix")
    states = [check_row(row, length) for row in records]
    require(states == ["aligned_weight", "stale_publication", "aligned_weight"], "unexpected result")
    require([row["publication"] for row in records] == [1, 2, 3], "unordered publications")
    healthy, fault, repaired = records
    for row in records[1:]:
        require(row["policy_version"] == healthy["policy_version"] and
                row["before"] == healthy["before"] and
                row["actor_sha256"] == healthy["actor_sha256"] and
                row["logprob"]["actor"] == healthy["logprob"]["actor"],
                "actor, worker, or initial state changed across runs")
    require(healthy["before"]["sha256"] != healthy["actor_sha256"], "unchanged checkpoint")
    require(healthy["logprob"]["rollout"] == repaired["logprob"]["rollout"],
            "the restored rollout differs from the healthy run")
    shift = [abs(old - new) for old, new in zip(
        fault["logprob"]["rollout"], healthy["logprob"]["rollout"], strict=True)]
    require(all(map(math.isfinite, shift)) and max(shift) > 0, "the fault has no proven score impact")
    return {"status": "verified", "states": dict(zip(("healthy", "fault", "repaired"), states)),
            "semantic_boundary": BOUNDARY, "first_affected_response_index": next(
                index for index, delta in enumerate(shift) if delta > 0),
            "max_abs_rollout_shift": max(shift), "per_token_rollout_shift": shift}


def sha_revision(revision):
    return isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision) is not None


def difference_packet(receipt, result, source_name, source_digest, diff_id):
    _, fault, _ = receipt["records"]
    return {
        "schema_version": 2, "diff_id": diff_id, "phase": "prefill",
        "boundary_kind": "weight_reload", "execution_order": fault["publication"],
        "observation": "native", "semantic_boundary": BOUNDARY, "upstream_replay_ids": [],
        "proof": {
            "aligned_prefix": True, "same_model_config_sample": True,
            "expected_transition_recorded": True, "source_state_recorded": True,
            "target_state_recorded": True, "post_transition_state_mismatch": True,
            "no_nonfinite": True, "target_transition_observation": "stale",
            "expected_state_digest": "sha256:" + fault["actor_sha256"],
            "target_before_state_digest": "sha256:" + fault["before"]["sha256"],
            "target_after_state_digest": "sha256:" + fault["after"]["sha256"],
            "impact_metric": "fixed_prefix_selected_token_raw_logprob_max_abs_shift",
            "impact_max_abs_diff": result["max_abs_rollout_shift"],
        },
        "root_cause": {"class": "Weight sync", "confidence": "CONFIRMED"},
        "source": {"train": "capture.py::main (controlled BF16 actor update)",
                   "infer": "capture.py::publish (verl CUDA IPC to the vLLM worker)"},
        "evidence": {"state_manifest": source_name, "before_after_report": source_name,
                     "event_log": source_name, "artifact_hashes": ["sha256:" + source_digest]},
        "replay": {"recommended_boundary": BOUNDARY, "side_effects_to_cover": [
            "resident BF16 parameter", "actor publication version", "prefix cache"], "status": "unsafe"},
        "repair": {"group_hint": "weight-reload-state-transition", "status": "not_started"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--packet", type=Path, help="Write a new MindSpeed-Agent Difference Packet v2")
    parser.add_argument("--diff-id", default="D901")
    args = parser.parse_args()
    if not re.fullmatch(r"D[0-9]{3,}", args.diff_id):
        parser.error("invalid difference ID")
    try:
        raw = args.receipt.read_bytes()
        receipt = json.loads(raw)
        result = check(receipt)
        if args.packet:
            packet = difference_packet(receipt, result, args.receipt.name,
                                       hashlib.sha256(raw).hexdigest(), args.diff_id)
            with args.packet.open("x", encoding="utf-8") as output:
                json.dump(packet, output, indent=2, allow_nan=False)
                output.write("\n")
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        parser.exit(2, f"Evidence rejected: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
