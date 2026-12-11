#!/usr/bin/env python3
"""Recheck the public Kimi K3 TP2 IPC comparison without a device."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


KDA_LAYERS = {f"model.layers.{index}.self_attn" for index in range(3)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def verify_ranks(round_id, live, reference):
    for rows in (live, reference):
        require(all(type(row["rank"]) is int for row in rows) and [row["rank"] for row in rows] == [0, 1],
                f"{round_id}: expected both TP ranks exactly once")
    for actual, expected in zip(live, reference, strict=True):
        layers = actual["layers"]
        require(layers.keys() == KDA_LAYERS and layers.keys() == expected["layers"].keys(),
                f"{round_id} rank {actual['rank']}: incomplete KDA layer coverage")
        for name, row in layers.items():
            ref = expected["layers"][name]
            require(all(valid_digest(item[key]) for key in ("source_sha256", "derived_sha256")
                        for item in (row, ref)),
                    f"{round_id} rank {actual['rank']} {name}: missing source or derived digest")
            require(row["source_sha256"] == ref["source_sha256"],
                    f"{round_id} rank {actual['rank']} {name}: source weight mismatch")
            require(row["derived_sha256"] == ref["derived_sha256"],
                    f"{round_id} rank {actual['rank']} {name}: packed weight mismatch")


def verify_requests(round_id, live, reference, request_ids):
    require(bool(live) and len(live) == len(reference), f"{round_id}: missing request evidence")
    for actual, expected in zip(live, reference, strict=True):
        for row in (actual, expected):
            identity = row["request_sha256"]
            require(valid_digest(identity) and identity not in request_ids,
                    f"{round_id}: missing or repeated request identity")
            request_ids.add(identity)
        count = actual["token_count"]
        require(type(count) is int and count > 0 and count == expected["token_count"],
                f"{round_id}: inconsistent generated token count")
        cursor = 0
        for span in actual["weight_versions"]:
            start, end = span["start"], span["end"]
            require(type(start) is int and type(end) is int and start == cursor and
                    start < end <= count and span["version"] == round_id,
                    f"{round_id}: unexpected native policy-version span")
            cursor = end
        require(cursor == count, f"{round_id}: missing policy-version coverage")
        for field in ("tokens_sha256", "logprobs_sha256"):
            require(valid_digest(actual[field]) and actual[field] == expected[field],
                    f"{round_id}: {field} differs from the cold response")


def verify(receipt):
    require(receipt["schema"] == "kimi-k3-tp2-ipc/v1", "Unexpected capture schema")
    require(valid_digest(receipt["capture_sha256"]), "Missing retained source capture digest")
    rounds = receipt["rounds"]
    require(len(rounds) == 2, "Expected two consecutive live weight updates")
    request_ids = set()
    previous_weights = {}
    counts = []
    seen_versions = set()
    cold_outputs = []
    for row in rounds:
        version = row["policy_version"]
        require(isinstance(version, str) and version and version not in seen_versions,
                "Expected distinct nonempty policy versions")
        seen_versions.add(version)
        live, ref = row["live"], row["cold"]
        verify_ranks(version, live["ranks"], ref["ranks"])
        for rank in live["ranks"]:
            for name, layer in rank["layers"].items():
                key = (rank["rank"], name)
                prior = previous_weights.get(key, {})
                for field in ("source_sha256", "derived_sha256"):
                    require(prior.get(field) != layer[field],
                            f"{version} rank {rank['rank']} {name}: reused the previous {field}")
                previous_weights[key] = layer
        verify_requests(version, live["requests"], ref["requests"], request_ids)
        cold_outputs.append([(item["tokens_sha256"], item["logprobs_sha256"]) for item in ref["requests"]])
        counts.append({"policy_version": version, "ranks": 2, "kda_layers_per_rank": 3,
                       "requests": len(live["requests"]),
                       "output_tokens": sum(req["token_count"] for req in live["requests"])})
    require(cold_outputs[0] != cold_outputs[1], "Both cold loads returned the same response signatures")
    return {"status": "verified", "rounds": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--provenance", type=Path)
    args = parser.parse_args()
    try:
        payload = args.receipt.read_bytes()
        receipt = json.loads(payload)
        if args.provenance is not None:
            provenance = json.loads(args.provenance.read_bytes())
            require(provenance["schema"] == "kimi-k3-tp2-ipc-provenance/v1" and
                    provenance["capture_sha256"] == receipt["capture_sha256"] and
                    provenance["public_receipt_sha256"] == sha256(payload).hexdigest(),
                    "Provenance does not match this capture and replay receipt")
        result = verify(receipt)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"TP2 IPC replay failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
