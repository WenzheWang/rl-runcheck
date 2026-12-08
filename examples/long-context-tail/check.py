# SPDX-License-Identifier: Apache-2.0
"""Replay a synthetic long-response train/rollout logprob comparison."""

import argparse
import json
import math
from pathlib import Path


SCHEMA = "long-context-tail/v1"
VALID = 4096
PAD = 8
MEAN_LIMIT = 5e-7
MAX_LIMIT = 5e-7
BUCKET_EDGES = (0, 1024, 2048, 3072, 4096)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def fixture(case):
    """Make deterministic observations; these are invented scores, not model output."""
    require(case in ("healthy", "fault"), "unknown fixture case")
    response = [1000 + (i * 17) % 997 for i in range(VALID + PAD)]
    owners = [i % 2 for i in range(VALID + PAD)]
    train = []
    for cp in range(2):
        for tp in range(2):
            train.append({"rank": cp * 2 + tp, "cp": cp, "tp": tp,
                          "scores": [{"position": i, "token_id": response[i],
                                      "logprob": -1.0 - (i % 13) * 0.0001}
                                     for i in range(VALID) if owners[i] == cp]})
    rollout = [{"position": i, "token_id": response[i],
                "logprob": -1.0 - (i % 13) * 0.0001 +
                (1e-5 if case == "fault" and i == VALID - 1 else 1e-7)}
               for i in range(VALID)]
    return {"schema": SCHEMA, "evidence_kind": "synthetic", "case": case,
            "prompt_token_ids": [2000 + i % 251 for i in range(8192)],
            "response_token_ids": response,
            "response_valid_mask": [True] * VALID + [False] * PAD,
            "cp_owner_by_response_index": owners,
            "cp_size": 2, "tp_size": 2,
            "rank_map": [{"rank": cp * 2 + tp, "cp": cp, "tp": tp}
                         for cp in range(2) for tp in range(2)],
            "train_shards": train, "rollout_scores": rollout,
            "limits": {"mean_abs_logprob": MEAN_LIMIT, "max_abs_logprob": MAX_LIMIT}}


def check(receipt):
    require(isinstance(receipt, dict) and receipt.get("schema") == SCHEMA and
            receipt.get("evidence_kind") == "synthetic", "unsupported receipt")
    require(receipt.get("case") in ("healthy", "fault"), "unknown case")
    prompt = receipt["prompt_token_ids"]
    response = receipt["response_token_ids"]
    mask = receipt["response_valid_mask"]
    owners = receipt["cp_owner_by_response_index"]
    require(isinstance(prompt, list) and len(prompt) >= 4096 and
            all(type(x) is int and x >= 0 for x in prompt), "invalid prompt tokens")
    require(isinstance(response, list) and len(response) == VALID + PAD and
            all(type(x) is int and x >= 0 for x in response), "invalid response tokens")
    require(isinstance(mask, list) and len(mask) == len(response) and
            all(type(x) is bool for x in mask) and mask == [True] * VALID + [False] * PAD,
            "invalid response mask or valid length")
    require(type(receipt["cp_size"]) is int and receipt["cp_size"] == 2 and
            type(receipt["tp_size"]) is int and receipt["tp_size"] == 2 and
            isinstance(owners, list) and
            all(type(x) is int for x in owners) and
            owners == [i % 2 for i in range(len(response))],
            "invalid CP ownership map")
    expected_map = [{"rank": cp * 2 + tp, "cp": cp, "tp": tp}
                    for cp in range(2) for tp in range(2)]
    require(isinstance(receipt["rank_map"], list) and
            all(isinstance(row, dict) and
                all(type(row.get(key)) is int for key in ("rank", "cp", "tp"))
                for row in receipt["rank_map"]) and
            receipt["rank_map"] == expected_map, "invalid rank map")
    require(receipt["limits"] == {"mean_abs_logprob": MEAN_LIMIT,
                                  "max_abs_logprob": MAX_LIMIT}, "changed limits")
    shards = receipt["train_shards"]
    require(isinstance(shards, list) and len(shards) == 4, "incomplete train shards")
    by_rank = {}
    for shard in shards:
        require(isinstance(shard, dict), "train shard must be an object")
        require(type(shard.get("rank")) is int and shard["rank"] in range(4) and
                type(shard.get("cp")) is int and type(shard.get("tp")) is int and
                shard["rank"] not in by_rank and
                {k: shard[k] for k in ("rank", "cp", "tp")} == expected_map[shard["rank"]],
                "duplicate or mismapped train rank")
        values = {}
        require(isinstance(shard.get("scores"), list), "missing train scores")
        for row in shard["scores"]:
            i = row["position"]
            require(type(i) is int and 0 <= i < len(response) and mask[i] and
                    owners[i] == shard["cp"], "train score on wrong or masked position")
            require(i not in values and type(row["token_id"]) is int and
                    row["token_id"] == response[i] and finite_number(row["logprob"]),
                    "duplicate, mismatched, or nonfinite train score")
            values[i] = row["logprob"]
        by_rank[shard["rank"]] = values
    train = {}
    for i in range(VALID):
        cp = owners[i]
        require(i in by_rank[cp * 2] and i in by_rank[cp * 2 + 1],
                "missing TP score at a valid position")
        a, b = by_rank[cp * 2][i], by_rank[cp * 2 + 1][i]
        require(a == b, "TP replicated scores disagree")
        train[i] = a
    rollout = {}
    require(isinstance(receipt["rollout_scores"], list), "missing rollout scores")
    for row in receipt["rollout_scores"]:
        i = row["position"]
        require(type(i) is int and 0 <= i < len(response) and mask[i],
                "rollout score on wrong or masked position")
        require(i not in rollout and type(row["token_id"]) is int and
                row["token_id"] == response[i] and finite_number(row["logprob"]),
                "duplicate, mismatched, or nonfinite rollout score")
        rollout[i] = row["logprob"]
    require(len(rollout) == VALID, "missing rollout score at a valid position")
    differences = [abs(train[i] - rollout[i]) for i in range(VALID)]
    require(all(math.isfinite(x) for x in differences), "nonfinite difference")
    buckets = []
    for start, end in zip(BUCKET_EDGES, BUCKET_EDGES[1:]):
        part = differences[start:end]
        buckets.append({"start": start, "end_exclusive": end, "valid_tokens": len(part),
                        "mean_abs_logprob": sum(part) / len(part),
                        "max_abs_logprob": max(part)})
    mean = sum(differences) / VALID
    maximum = max(differences)
    violations = [i for i, value in enumerate(differences) if value > MAX_LIMIT]
    return {"schema": SCHEMA, "case": receipt["case"],
            "status": "fail" if mean > MEAN_LIMIT or maximum > MAX_LIMIT else "pass",
            "prompt_tokens": len(prompt), "response_tokens": len(response),
            "valid_response_tokens": VALID, "scored_positions": VALID,
            "score_unit": "absolute selected-token logprob difference",
            "mean_abs_logprob": mean, "max_abs_logprob": maximum,
            "limits": receipt["limits"], "buckets": buckets,
            "first_max_violation_position": violations[0] if violations else None,
            "tail_max_violation_position": violations[-1] if violations else None}


def paired_check(healthy, fault):
    for key in ("prompt_token_ids", "response_token_ids", "response_valid_mask",
                "cp_owner_by_response_index", "rank_map", "limits"):
        require(healthy[key] == fault[key], "paired inputs or mapping changed: " + key)
    require(healthy["case"] == "healthy" and fault["case"] == "fault" and
            healthy["train_shards"] == fault["train_shards"], "paired train scores changed")
    changes = [(a, b) for a, b in zip(healthy["rollout_scores"],
                                      fault["rollout_scores"], strict=True) if a != b]
    require(len(changes) == 1 and changes[0][0]["position"] == VALID - 1 and
            changes[0][0]["position"] == changes[0][1]["position"] and
            changes[0][0]["token_id"] == changes[0][1]["token_id"] and
            {k: v for k, v in changes[0][0].items() if k != "logprob"} ==
            {k: v for k, v in changes[0][1].items() if k != "logprob"},
            "pair must change only the final valid rollout score")
    good, bad = check(healthy), check(fault)
    require(good["status"] == "pass" and bad["status"] == "fail", "unexpected pair result")
    return {"schema": SCHEMA, "evidence_kind": "synthetic", "healthy": good, "fault": bad}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, help="Check one JSON receipt")
    parser.add_argument("--emit-receipt", choices=("healthy", "fault"),
                        help="Print a generated receipt instead of a report")
    args = parser.parse_args()
    if args.receipt and args.emit_receipt:
        parser.error("choose receipt input or generated receipt output")
    try:
        if args.emit_receipt:
            result = fixture(args.emit_receipt)
        elif args.receipt:
            result = check(json.loads(args.receipt.read_text(encoding="utf-8")))
        else:
            result = paired_check(fixture("healthy"), fixture("fault"))
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        parser.exit(2, f"Evidence rejected: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
