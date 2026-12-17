"""Capture the publication roster mechanism on CUDA or Ascend devices.

Run once with torchrun and one process per device. The program drives a controlled
BF16 tensor publication and a gated TP projection. Gloo mode transports the tensors
on CPU while reading back and computing on allocated CUDA devices.
"""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["nccl", "hccl", "gloo-cuda"], required=True)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch.distributed as dist
    from rl_fault_proxy.publication_roster import audit

    if args.backend == "hccl":
        import torch_npu  # noqa: F401
        accelerator = torch.npu
        device_type = "npu"
    else:
        accelerator = torch.cuda
        device_type = "cuda"
    rank = int(os.environ["RANK"])
    size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    local_size = int(os.environ["LOCAL_WORLD_SIZE"])
    if accelerator.device_count() != local_size or args.tp < 2 or size != 2 * args.tp:
        raise RuntimeError("Expected two complete TP replicas and one visible device per local process")
    accelerator.set_device(local_rank)
    device = torch.device(device_type, local_rank)
    backend = "gloo" if args.backend == "gloo-cuda" else args.backend
    transport_device = torch.device("cpu") if backend == "gloo" else device
    dist.init_process_group(backend, timeout=timedelta(seconds=120))
    replica, tp_rank = divmod(rank, args.tp)
    groups = [dist.new_group(list(range(r * args.tp, (r + 1) * args.tp))) for r in range(2)]
    warmup = torch.ones(1, device=transport_device)
    dist.all_reduce(warmup)
    assert warmup.item() == size
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
    dist.barrier()

    def digest(tensor):
        raw = tensor.detach().cpu().contiguous().view(torch.uint8)
        return hashlib.sha256(bytes(raw.flatten().tolist())).hexdigest()

    def expected(update):
        values = torch.arange(args.tp * 16, dtype=torch.float32).reshape(args.tp, 4, 4)
        return (values + update).to(torch.bfloat16)

    def scope(update):
        return {"run": "device-probe", "attempt": "capture-1", "update": update, "publication": f"p{update}"}

    def shard_row(r, observed):
        replica_id, local_tp_rank = divmod(r, args.tp)
        return {"replica": replica_id, "tp_rank": local_tp_rank, "worker": f"worker-{r}",
                "sha256": digest(observed)}

    def publish(update):
        payload = torch.empty((args.tp, 4, 4), dtype=torch.bfloat16, device=transport_device)
        if rank == 0:
            payload.copy_(expected(update))
        dist.broadcast(payload, src=0)
        return payload[tp_rank].to(device=device, copy=True)

    def check(case, update, active, expected_verdict, expected_reason=None, packet=None):
        publication = scope(update)
        row = {**shard_row(rank, active), "scope": publication} if packet is None else packet
        target = size - 1
        keys = range(size - 1) if case == "missing" else range(size)
        started = time.perf_counter()
        (args.out / f"{case}.{rank}.json").write_text(json.dumps(row), encoding="utf-8")
        dist.barrier()
        decision = torch.zeros(1, dtype=torch.int32, device=transport_device)
        if rank == 0:
            intended = expected(update)
            receipt = {
                "schema": "rollout-publication-roster/v1",
                "scope": publication,
                "roster": [shard_row(r, intended[r % args.tp]) for r in range(size)],
                "readbacks": [json.loads((args.out / f"{case}.{r}.json").read_bytes()) for r in keys],
            }
            if case == "cross_replica":
                receipt["readbacks"][-1] = receipt["readbacks"][args.tp - 1]
            report = audit(receipt)
            matches = report["verdict"] == expected_verdict
            if expected_reason:
                counts = report["counts"]
                matches &= counts[expected_reason] == 1
                matches &= report["first"][expected_reason] == {"replica": 1, "tp_rank": target % args.tp}
            if case == "cross_replica":
                matches &= report["counts"]["duplicate"] == report["counts"]["missing"] == 1
                matches &= report["first"]["duplicate"] == {"replica": 0, "tp_rank": target % args.tp}
            decision.fill_(1 if matches and report["verdict"] == "verified" else 0 if matches else -1)
            (args.out / f"{case}.receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        dist.broadcast(decision, src=0)
        allowed = int(decision.item())
        if allowed < 0:
            raise RuntimeError(f"Unexpected roster diagnosis for {case}")
        entries = int(allowed == 1)
        if entries:
            result = active.float().sum(dim=1, keepdim=True).to(device=transport_device)
            dist.all_reduce(result, group=groups[replica])
            reference = expected(update).float().sum(dim=(0, 2)).reshape(4, 1)
            torch.testing.assert_close(result.cpu(), reference, atol=0, rtol=0)
        per_rank = torch.tensor([entries], dtype=torch.int32, device=transport_device)
        dist.all_reduce(per_rank)
        participants = int(per_rank.item())
        assert participants == (size if allowed else 0)
        if rank == 0:
            record = {"case": case, "update": update, "work_unit": f"projection-{update}",
                      "ran_projection": participants, "verdict": report["verdict"],
                      "reasons": report["counts"], "locations": report["first"],
                      "elapsed_ms": (time.perf_counter() - started) * 1000}
            (args.out / f"{case}.result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return row

    try:
        first = publish(1)
        old_receipt = check("healthy", 1, first, "verified")
        current = publish(2)
        target = rank == size - 1
        check("stale_weight", 2, first if target else current, "failed_check", "stale")
        check("old_receipt", 2, current, "failed_check", "foreign", old_receipt if target else None)
        current_readback = {**shard_row(rank, current), "scope": scope(2)}
        obsolete_worker = dict(current_readback, worker="retired-worker") if target else None
        check("old_worker", 2, current, "failed_check", "wrong_worker", obsolete_worker)
        check("missing", 2, current, "missing_evidence", "missing")
        check("cross_replica", 2, current, "failed_check", "missing")
        check("repaired", 2, current, "verified")
        if rank == 0:
            summary = {"status": "passed", "backend": args.backend, "ranks": size, "tp": args.tp,
                       "scope": "controlled BF16 tensor publication and TP projection",
                       "cases": [json.loads(file.read_bytes()) for file in sorted(args.out.glob("*.result.json"))]}
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
