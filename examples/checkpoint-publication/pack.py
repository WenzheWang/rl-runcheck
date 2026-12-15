"""Pack native launcher receipts and a CPU checkpoint audit into one portable JSON file."""
import argparse
import hashlib
import json
from pathlib import Path

from rl_fault_proxy.checkpoint_publication import SCHEMA
from rl_fault_proxy.contracts import ContractError, canonical_hash, load_json


def _scope(row):
    if row["update_id"] != f'{row["job_id"]}:{row["step"]}':
        raise ContractError("update ID does not match run and step")
    return {"run_id": row["job_id"], "step": row["step"]}


def _worker(row, **extra):
    return {**_scope(row), "rank": row["tp_rank"], "parameter": row["parameter"],
            "pid": row["pid"], "digest": row["digest"], **extra}


def packet(attempt, checkpoint):
    root = attempt / "update-capture"
    gate = load_json(root / "full-checkpoint-gate.json")
    binding = _scope(gate)
    update = root / f'update-{binding["step"]:08d}'
    publication = {}
    for boundary in ("actor", "wire", "received"):
        publication[boundary] = {}
        for rank in (0, 1):
            path = update / f"full-{boundary}-{rank}.json"
            if not path.exists():
                continue
            row = load_json(path)
            if row["boundary"] != boundary or row["job_id"] != binding["run_id"] or row["step"] != binding["step"]:
                raise ContractError(f"{boundary}.{rank} belongs to another publication")
            publication[boundary][str(rank)] = {
                **binding, "rank": row["rank"], "tensor_count": len(row["weights"]),
                "manifest_sha256": canonical_hash(row["weights"]),
            }

    def readback(name):
        rows = gate[name]
        ranks = [row["tp_rank"] for row in rows]
        if set(ranks) - {0, 1} or len(ranks) != len(set(ranks)):
            raise ContractError(f"{name} contains invalid or duplicate ranks")
        return {str(row["tp_rank"]): _worker(row) for row in rows}

    def bind_request(row, fields):
        expected = {**binding, "job_id": binding["run_id"],
                    "update_id": f'{binding["run_id"]}:{binding["step"]}'}
        for key, value in expected.items():
            if key in row and (type(row[key]) is not type(value) or row[key] != value):
                raise ContractError("request evidence belongs to another publication")
        return {**binding, **{key: row[key] for key in fields if key in row}}

    def completion(row):
        result = bind_request(row, ("request_id", "before", "after", "token_ids", "logprobs"))
        request_id = row["request_id"]
        filename = "tp2-engine-" + hashlib.sha256(request_id.encode()).hexdigest() + ".json"
        if not (update / filename).exists():
            return result
        completed = load_json(update / filename)
        if (_scope(completed) != binding or completed["parameter"] != gate["parameter"]
                or completed["external_request_id"] != request_id
                or completed["response_ids"] != row["token_ids"] or completed["token_count"] != len(row["token_ids"])):
            raise ContractError("native completion belongs to another request or trajectory")
        result["prompt_sha256"] = canonical_hash(completed["prompt_ids"])
        result["completed_token_ids"] = completed["response_ids"]
        return result

    sample = {**binding, "parameter": gate["parameter"], "expected": gate["expected"]}
    for key, source in (("initial", "initial_readback"), ("repaired", "repaired_readback")):
        if source in gate:
            sample[key] = readback(source)
    result = {"schema": SCHEMA, **binding, "checkpoint": checkpoint,
              "publication": publication, "sample": sample}
    if "blocked_request" in gate:
        result["blocked"] = bind_request(gate["blocked_request"], (
            "request_id", "native_exception", "native_rejection", "before", "after", "post_rejection_samples"))
    if "first_request" in gate:
        first = completion(gate["first_request"])
        execution = {}
        for rank in (0, 1):
            path = update / f"tp2-request-rank-{rank}.json"
            if path.exists():
                row = load_json(path)
                execution[str(rank)] = _worker(row, request_id=row["external_request_id"],
                                                scheduler_id=row["scheduler_request_id"])
        first["execution"] = execution
        if "0" in execution:
            first["scheduler_id"] = execution["0"]["scheduler_id"]
        result["first"] = first
    if "repeated_request" in gate:
        result["control"] = completion(gate["repeated_request"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("checkpoint_audit", type=Path)
    args = parser.parse_args()
    print(json.dumps(packet(args.attempt, load_json(args.checkpoint_audit)), indent=2, allow_nan=False))
