"""Verify the archived two-rank native MXFP8 component experiment."""

import argparse
import json
import math
import re
from pathlib import Path


def verify(receipt):
    if (receipt["schema"], receipt["local_shape_mkn"], receipt["scale_group"]) != (
        "ascend-native-mxfp8-tp2/v1", [16, 256, 128], 32
    ):
        raise ValueError("Unexpected native MXFP8 component geometry")
    ranks = receipt["ranks"]
    if [rank["rank"] for rank in ranks] != [0, 1]:
        raise ValueError("Expected rank 0 and rank 1 receipts")
    if [len(rank["updates"]) for rank in ranks] != [2, 2]:
        raise ValueError("Expected two real updates on each rank")
    rounds = []
    for update, (left, right) in enumerate(zip(*(rank["updates"] for rank in ranks), strict=True), 1):
        for arm in ("previous", "cold", "healthy", "stale", "repair"):
            if left[arm]["global_output_sha256"] != right[arm]["global_output_sha256"]:
                raise ValueError(f"Update {update} disagrees across ranks after the {arm} all-reduce")
        if left["stale"]["global_output_sha256"] == left["cold"]["global_output_sha256"]:
            raise ValueError(f"Update {update} does not show a stale-scale change in the combined output")
        for rank, row in enumerate((left, right)):
            cold, previous, stale = (row[arm] for arm in ("cold", "previous", "stale"))
            stale_expected = cold if rank == 0 else previous
            if (row["rank"], row["update"], row["factor"]) != (rank, update, 2**update):
                raise ValueError(f"Unexpected identity at rank {rank}, update {update}")
            if cold != row["healthy"] or cold != row["repair"]:
                raise ValueError(f"Rank {rank}, update {update} does not match cold after loading and repair")
            if update > 1 and previous != ranks[rank]["updates"][update - 2]["cold"]:
                raise ValueError(f"Rank {rank} previous control is from a different update")
            if not all(re.fullmatch(r"[a-f0-9]{64}", row[key]) for key in (
                    "received_value_sha256", "received_scale_sha256")):
                raise ValueError(f"Rank {rank}, update {update} is missing the transport digests")
            if (previous["value_sha256"] != cold["value_sha256"]
                    or stale["value_sha256"] != cold["value_sha256"]
                    or previous["scale_sha256"] == cold["scale_sha256"]
                    or stale["scale_sha256"] != stale_expected["scale_sha256"]
                    or stale["local_output_sha256"] != stale_expected["local_output_sha256"]):
                raise ValueError(f"Rank {rank}, update {update} does not isolate the intended scale")
        for metric in ("global_max_abs", "global_max_relative"):
            if left[metric] != right[metric] or not math.isfinite(left[metric]) or left[metric] <= 0:
                raise ValueError(f"Update {update} has inconsistent {metric}")
        rounds.append({"update": update, "fault_rank": 1, "boundary": "derived_state",
                       "global_max_abs": left["global_max_abs"],
                       "global_max_relative": left["global_max_relative"]})
    return {"status": "verified", "scope": receipt["scope"], "rounds": rounds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.receipt.read_text(encoding="utf-8"))), allow_nan=False))


if __name__ == "__main__":
    main()
