# Gate rollout after an Ascend optimizer step

An HCCL receive can complete while a TP worker is still using its previous shard. In this controlled run, the caller paused rollout, checked both active shards with RunCheck, and resumed only after both rank checks passed. The same workers handled the healthy, fault and repair paths.

The actor ran one reward-weighted SGD step on the FP32 `lm_head.weight` of a generated two-layer Qwen2 with a frozen BF16 backbone. The exported head was BF16, and both TP2 shards changed. One 950DT hosted the actor and sender, and two hosted vLLM-Ascend rollout. The two four-token continuations and rewards of +1 and −1 are recorded in the [receipt](receipt.json). This is a controlled optimizer step, with scope limited to one parameter and one paused engine.

```mermaid
flowchart LR
    A["Actor updates BF16 export"] --> B["HCCL transfers both shards"]
    B --> C{"Both active shards verified?"}
    C -->|Yes| D["Resume engine, record first request"]
    C -->|Stale or missing| E["Keep engine paused, reject request"]
    E --> F["Retransmit or collect missing readback"]
    F --> C
```

| Control | What HCCL and readback showed | Observed rollout |
| --- | --- | --- |
| Healthy | Both ranks received and loaded the updated shards. | First eight tokens reported the new policy. All eight fixed-trajectory logprobs matched the independent cold load exactly. |
| Rank 1 skips the load | Both ranks received the update. Rank 1's active shard retained the previous digest. | Native API returned HTTP 503 with `engine_paused`. The generation counter stayed at 64. |
| Rank 1 readback omitted | The sender retransmitted the intended weights. Only rank 0 had a readback at the decision point. | Native API returned HTTP 503, with the generation counter still at 64. |
| Repair with both readbacks | Both active digests now matched the cold-loaded updated model. | The same engine resumed. The first eight tokens carried the repair version, and all eight fixed logprobs matched cold load. |

The positive controls and the reset use independent cold loads of the before and after weights. Healthy versus repaired engine requests have different version labels bound to the same updated weight bytes. The probe checks the engine counter before and after the rejected request. The archived result includes native rank and request observations and omits worker process IDs. A receipt replay cannot infer what would happen to requests already decoding.

## Replay offline

Run the [wheel verifier](../../scripts/verify_release_wheel.py) with a built wheel, using the [release checklist](../../docs/releases.md) for installation instructions. It checks the recorded rejection and cold controls and replays the four arms through `diagnose vllm-weight-update-group`. The healthy and repaired arms return 0, skipped-load returns 10 with the worker boundary on TP1, and missing readback returns 20. The CLI audits archived evidence, and the experiment's caller owns live pause and resume.
