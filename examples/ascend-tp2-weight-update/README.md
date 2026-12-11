# A stale BF16 shard under a fresh rollout version

An isolated vLLM-Ascend engine ran a small randomly initialized Qwen2 model on two Ascend 950DT devices. The actor published `lm_head.weight` through native NPU IPC. In the fault case the sender used an older checkpoint shard for TP rank 1. The worker loaded the bytes it received, and the first request carried the new version across all three generated tokens. Only the per-rank checksum join exposed the stale payload.

The JSON files project the observed actor, payload, and active-weight digests into rank-local records. One engine-level record preserves the original request ID, generated token count, and native version spans. The update IDs and ordinal fields identify the case and collection order in the projection. [Provenance](provenance.json) records the runtime and source receipt hashes.

## Replay from an installed development wheel

Run these commands with the case directory as the current folder. This replay needs Python and the candidate wheel. It uses the archived records to check the selected parameter and first request.

```sh
rl-runcheck diagnose --format text --exit-policy ci vllm-weight-update-group healthy.spec.json healthy.evidence.json
rl-runcheck diagnose --format text --exit-policy ci vllm-weight-update-group stale-rank1.spec.json stale-rank1.evidence.json
rl-runcheck diagnose --format text --exit-policy ci vllm-weight-update-group repaired.spec.json repaired.evidence.json
```

| Case | Expected CLI verdict | CI exit |
| --- | --- | --- |
| Healthy | Both declared ranks and the engine request agree. | 0 |
| Stale rank 1 | TP rank 1 fails at `transfer`. The engine request version check passes. | 10 |
| Repaired | Both declared ranks and the engine request agree. | 0 |
| Missing rank | The wheel check removes rank 1 from the repaired receipt. Coverage remains incomplete. | 20 |
| Cross-update | The wheel check substitutes the healthy rank 1 record into the repaired update without changing its identity. The CLI refuses the mixed receipt even though the weight bytes match. | 2 |
| Worker omission control | The wheel check gives rank 1 the intended sent digest and retains the older active digest. Only `worker` fails. This is a derived offline control. | 10 |
| Stale request control | The wheel check retains the repaired weight digests and gives the engine request an older version span. Both ranks pass and `requests` fails. This is a derived offline control. | 10 |

The device canary also measured a maximum absolute logprob shift of 0.61985 across seven fixed prompt positions, with exact recovery on repair. That measurement is recorded in the provenance. This CLI replay checks checksums and native generated-token version spans. The device experiment covers one BF16 parameter on one TP2 engine.
