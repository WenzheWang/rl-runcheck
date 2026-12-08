# SPDX-License-Identifier: Apache-2.0
"""Replay a two-rank, top-2 expert route and check its stage receipts."""

import argparse
import json
from pathlib import Path


SCHEMA = "empty-ep-rank/v1"
STAGES = ("route", "dispatch", "expert", "combine")
OWNERS = (0, 0, 0, 1, 1, 1)
TOKENS = (
    {"id": 0, "source_rank": 0, "value": 4, "scores": [9, 3, 1, 0, 0, 0]},
    {"id": 1, "source_rank": 1, "value": 8, "scores": [2, 6, 1, 0, 0, 0]},
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def replay():
    """Compute route, dispatch, expert results and source-side combine in order."""
    routes = {rank: [] for rank in (0, 1)}
    sends = {rank: [] for rank in (0, 1)}
    receives = {rank: [] for rank in (0, 1)}
    outputs = {rank: [] for rank in (0, 1)}
    combines = {rank: [] for rank in (0, 1)}

    for token in TOKENS:
        selected = sorted(range(len(OWNERS)), key=lambda expert: (-token["scores"][expert], expert))[:2]
        total = sum(token["scores"][expert] for expert in selected)
        require(total > 0, "top-2 scores must have positive sum")
        for expert in selected:
            item = {"token": token["id"], "source_rank": token["source_rank"],
                    "expert": expert, "owner_rank": OWNERS[expert],
                    "value": token["value"], "weight": token["scores"][expert] / total}
            routes[token["source_rank"]].append(item)
            sends[token["source_rank"]].append(item)

    # Each send is delivered to the declared expert owner, even across ranks.
    for rank in (0, 1):
        for item in sends[rank]:
            receives[item["owner_rank"]].append(item)
    for rank in (0, 1):
        for item in receives[rank]:
            expert = item["expert"]
            outputs[rank].append({**item, "expert_value": item["value"] * (expert + 1) + expert})
    for rank in (0, 1):
        for item in outputs[rank]:
            combines[item["source_rank"]].append(item)

    rows = []
    for stage in STAGES:
        for rank in (0, 1):
            if stage == "route":
                data = {"selected": routes[rank]}
            elif stage == "dispatch":
                data = {"sent": sends[rank], "received": receives[rank],
                        "local_counts": [sum(item["expert"] == expert for item in receives[rank])
                                         for expert, owner in enumerate(OWNERS) if owner == rank]}
            elif stage == "expert":
                data = {"outputs": outputs[rank]}
            else:
                data = {"contributions": combines[rank],
                        "token_outputs": [
                            {"token": token["id"], "value": sum(
                                item["weight"] * item["expert_value"]
                                for item in combines[rank] if item["token"] == token["id"])}
                            for token in TOKENS if token["source_rank"] == rank]}
            rows.append({"stage": stage, "rank": rank, **data})
    return rows


def make_receipt(skip_empty_rank_dispatch=False):
    rows = replay()
    if skip_empty_rank_dispatch:
        rows = [row for row in rows if (row["stage"], row["rank"]) != ("dispatch", 1)]
    return {"schema": SCHEMA, "top_k": 2, "expert_owners": list(OWNERS),
            "tokens": [dict(token) for token in TOKENS], "rows": rows}


def check(receipt):
    """Allow only the single demonstrated missing receipt; reject other evidence drift."""
    require(type(receipt) is dict and set(receipt) ==
            {"schema", "top_k", "expert_owners", "tokens", "rows"}, "bad receipt fields")
    require(receipt["schema"] == SCHEMA and type(receipt["top_k"]) is int and
            receipt["top_k"] == 2 and receipt["expert_owners"] == list(OWNERS) and
            receipt["tokens"] == list(TOKENS), "unsupported replay configuration")
    require(type(receipt["rows"]) is list, "rows must be a list")
    expected = {(row["stage"], row["rank"]): row for row in replay()}
    observed = {}
    for row in receipt["rows"]:
        require(type(row) is dict and type(row.get("stage")) is str and
                type(row.get("rank")) is int, "malformed stage row")
        key = row["stage"], row["rank"]
        require(key in expected, "foreign stage or rank")
        require(key not in observed, "duplicate stage/rank row")
        require(json.dumps(row, sort_keys=True, allow_nan=False) ==
                json.dumps(expected[key], sort_keys=True, allow_nan=False),
                f"invalid {key[0]} rank {key[1]} data")
        observed[key] = row
    missing = set(expected) - set(observed)
    require(missing in (set(), {("dispatch", 1)}), "unsupported missing stage rows")
    require(list(observed) == [key for key in expected if key in observed],
            "stage rows out of order")
    empty_experts = [expert for expert in range(len(OWNERS)) if all(
        item["expert"] != expert for row in expected.values()
        if row["stage"] == "route" for item in row["selected"])]
    return {"schema": SCHEMA, "status": "healthy" if not missing else "fault_observed",
            "first_boundary": None if not missing else "dispatch.rank_1_participation",
            "missing_rows": [{"stage": stage, "rank": rank} for stage, rank in sorted(missing)],
            "empty_experts": empty_experts, "empty_rank": 1,
            "empty_rank_dispatch_counts": expected[("dispatch", 1)]["local_counts"],
            "token_outputs": [row["token_outputs"] for row in replay()
                              if row["stage"] == "combine"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--case", choices=("healthy", "fault", "pair"), default="pair")
    mode.add_argument("--receipt", type=Path, help="Check a saved JSON receipt instead")
    mode.add_argument("--emit-receipt", choices=("healthy", "fault"), help="Print a generated receipt")
    args = parser.parse_args()
    try:
        if args.receipt:
            result = check(json.loads(args.receipt.read_text(encoding="utf-8")))
        elif args.emit_receipt:
            result = make_receipt(args.emit_receipt == "fault")
        elif args.case == "pair":
            result = {"evidence_kind": "synthetic", **{name: check(make_receipt(name == "fault"))
                                                        for name in ("healthy", "fault")}}
        else:
            result = check(make_receipt(args.case == "fault"))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Evidence rejected: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
