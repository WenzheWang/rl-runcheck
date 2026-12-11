# Locate an Ascend TP2 rollout update fault

The first request can report a fresh version while one rank still uses stale weights. It can also report an old version while both ranks use the intended weights. RunCheck checks the actor's intended bytes, the sent shard and the active weight on each TP rank. It checks the native request version spans once at the shared engine.

![Two rank-local checksum chains and the shared engine's request version record feed one RunCheck report.](../../docs/ascend-tp2-boundaries.svg)

An isolated vLLM-Ascend engine ran a randomly initialized two-layer Qwen2 model on two Ascend 950DT devices. The canary updated one BF16 parameter, `lm_head.weight`, through native NPU IPC. It ran a healthy update, three controlled faults and a repair.

| Device case | Actor version | Native request | RunCheck boundary | CI exit |
| --- | --- | --- | --- | --- |
| Healthy | `v1` | `v1` | Both rank checks and the request check pass. | 0 |
| Sender transmits an old TP1 shard | `v2` | `v2` | TP1 fails at `transfer`. The worker holds the bytes it received. | 10 |
| TP1 skips loading the correct shard | `v3` | `v3` | TP1 fails at `worker`. The receiver observed the intended bytes. | 10 |
| The engine retains the old request version | `v4` | `v3` | The engine fails at `requests`. Both ranks hold the intended bytes. | 10 |
| Repaired | `v4` | `v4` | Both rank checks and the request check pass. | 0 |

The sender and worker faults caused the same maximum absolute logprob difference of 0.619852 across seven fixed prompt positions. The request-version fault and the repair both matched the healthy fixed-position logprobs, generated token IDs, and generated-token logprobs exactly. The device canary measured those values. The CPU replay is scoped to the saved digests and native version spans.

## Replay from an installed development wheel

Run these commands from the case directory with the development wheel installed. The three fault commands return exit code 10 by design.

```sh
rl-runcheck diagnose --format text --exit-policy ci vllm-weight-update-group healthy.spec.json healthy.evidence.json
rl-runcheck diagnose --format text --exit-policy ci vllm-weight-update-group stale-rank1.spec.json stale-rank1.evidence.json
rl-runcheck diagnose --format text --exit-policy ci vllm-weight-update-group worker-skipped-rank1.spec.json worker-skipped-rank1.evidence.json
rl-runcheck diagnose --format text --exit-policy ci vllm-weight-update-group stale-request.spec.json stale-request.evidence.json
rl-runcheck diagnose --format text --exit-policy ci vllm-weight-update-group repaired.spec.json repaired.evidence.json
```

The release verifier also constructs two offline controls. Removing TP1's receipt returns 20 for incomplete evidence. Copying TP1's healthy receipt into the repaired update returns 2 for a foreign update, even when the tensor bytes match.

[Provenance](provenance.json) records the runtime versions, source record hashes and published fields. Rank records use the caller's declared update version. The engine record preserves the independently observed native version spans. This development case is separate from the published RC2 archive.
