# Publication readback across rollout replicas

A local TP rank belongs to a replica. Two workers can both report TP rank 3, and
a receipt from an earlier update or worker incarnation can contain valid bytes.
A caller freezes the expected roster before collecting a publication. Each slot
names the replica, TP rank, worker incarnation and publisher's expected active
tensor digest. Each observed readback carries its own run, attempt, update and
publication. RunCheck checks exact membership and reports counts and the first
affected slot for each finding.

```sh
rl-runcheck diagnose --exit-policy ci --format text publication-roster examples/publication-roster/ascend/cross_replica.json
rl-runcheck diagnose --exit-policy ci publication-roster examples/publication-roster/ascend/repaired.json
```

| Receipt | Condition | CI exit |
| --- | --- | --- |
| `healthy` | All declared slots and current digests match. | 0 |
| `stale_weight` | The final rank in replica 1 still holds the previous BF16 shard. | 10 |
| `old_receipt` | Replica 1 supplies a readback from the prior update. The current readback is still missing. | 10 |
| `old_worker` | Current bytes carry the wrong worker incarnation. | 10 |
| `missing` | The last rank in replica 1 has no captured readback. | 20 |
| `cross_replica` | A duplicated readback from replica 0 replaces the last readback in replica 1. | 10 |
| `repaired` | A current reread restores coverage for the same publication. | 0 |

The offline check accepts only the declared scope, exact membership and current digests.
It treats a pure omission as missing evidence and a conflicting receipt as a failed check.
The normal report exit policy leaves verdicts in the output. A malformed receipt returns 2.
The report stays bounded as the number of slots grows.

## What the device probe checks

The capture broadcasts a small BF16 tensor, samples actual active bytes from
each device and audits the roster before running one TP projection per replica.
The caller broadcasts the decision to all participating ranks. Healthy and
repaired cases run and compare their outputs against a CPU reference. Rejected
cases execute zero projections. The stale shard, old receipt, wrong incarnation,
omission and replay are controlled faults. A worker incarnation identifies one
process lifetime in a production collector. The probe substitutes the identifier
as a controlled input.

Use an installed RunCheck wheel, compatible PyTorch and one process per assigned
device. Example on an already allocated Ascend node:

```sh
torchrun --standalone --nproc-per-node=8 examples/publication-roster/capture.py --backend hccl --tp 4 --out new-evidence
```

The [device evidence](provenance.json) covers a pre-execution boundary on four
A800 GPUs split over two nodes (two TP2 replicas), and eight Ascend 950DTs on one node
(two TP4 replicas). A800 uses Gloo for cross-node transport and CUDA for active-weight
readback and projection. Ascend uses HCCL. On both backends, the five fault cases
executed no projections, then the repaired case resumed on every declared slot. Native vLLM request admission, optimizer behavior, cross-node HCCL,
collective retries, partial-serving policies and deployment throughput need
their own evidence. The 1,024- and 16,384-slot source tests exercise offline
receipt handling with generated inputs.
