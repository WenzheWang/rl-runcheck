# One vLLM publication through the first GRPO loss

This archive records controlled runs of Qwen3-0.6B BF16 on two A800 GPUs, one TP2 rollout replica, CUDA IPC, vLLM 0.33.0 and RL-Insight 0.4.0 with Tempo. The publisher and IPC digests are compared with one sampled down projection shard per rank. The native Weight Checker additionally reported 226 parameter digests on each observed rank. The request version was read from vLLM. A trace identifies the same request and a trainer record counts matching trajectories that entered actual loss.

From the matching source distribution, with its wheel installed:

```sh
cd examples/a800-native-update
rl-runcheck diagnose --format text --exit-policy ci native-update spec.json omitted_apply.json --case omitted_apply
```

| Case | First finding | Generated / delivered tokens on the request | Matches in actual loss | CI exit |
| --- | --- | ---: | ---: | ---: |
| `healthy` | Both ranks match update 0; request policy and trace match | 101 / 101 | 1 | 0 |
| `omitted_apply` | Rank 1 still has pre-application bytes at update 1 | 0 / 0 | 0 | 10 |
| `missing_readback` | Rank 1 readback is absent at update 1 | 0 / 0 | 0 | 20 |
| `repaired` | Both ranks match update 1 after reapplication; request policy and trace match | 179 / 179 | 1 | 0 |

Use the case in the independently selected specification as the expected scope. The CLI verifies candidate, change, attempt and update at every present boundary. Passing `repaired.json` with `--case omitted_apply` exits 10 with a scope mismatch, even though both belong to update 1. A confirmed failure also exits 10 when another boundary is missing. Malformed inputs exit 2. Without `--exit-policy ci`, successfully generated reports maintain the normal report-only exit policy.

The fixture uses equality-preserving pseudonyms for digests and identifiers. It contains numeric observations, rank indices and version strings. Prompts, tokens, original IDs, raw trace bodies, internal paths, model weights and the controller repository are excluded. The example is a controlled development regression. The replay checks the saved evidence for consistency and assumes a trusted publisher specification and collector. It does not authenticate their origin, reproduce GPU execution, establish independent holdout accuracy or authorize candidate promotion.
