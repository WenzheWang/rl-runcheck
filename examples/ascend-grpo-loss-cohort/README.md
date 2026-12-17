# Ascend GRPO loss cohort

The [receipt](receipt.json) archives three native synchronous GRPO update-2 runs on Ascend 950DT with Qwen3-0.6B, BF16 and TP1. Fixed per-prompt replica seeds kept the four actual worker loss inputs identical across arms. The response, response mask, old logprob and advantage fingerprints all match. Each arm consumed four rows and 128 active loss tokens.

| Arm | Sampled rank-0 request readbacks | Replay outcome |
| --- | --- | --- |
| `healthy` | 4 of 4 | Verified. The active projection agrees with the publisher before request release. |
| `old_weight` | 4 of 4 | Failed check. A controlled stale rank-0 projection was observed while installed. The healthy projection was then restored and independently matched the publisher before four requests were released. |
| `missing_readback` | 3 of 4 | Missing evidence. The optional snapshot for the second logical replica was absent; its digest is not inferred from the other requests. |

The archived [earlier launcher case](../ascend-grpo-launcher/README.md) contains one of four request readbacks. The new cohort increases request-side coverage for the sampled projection. In the controlled old-weight run, rollout generation began after the worker restored the published projection.

## Replay

From the source distribution or repository root with the wheel installed:

```bash
rl-runcheck diagnose --format text --exit-policy ci resume-update examples/ascend-grpo-loss-cohort/receipt.json
```

The positive cohort returns exit 0 and reports each arm's outcome and readback coverage. Both offline negative controls mutate copies of the archived receipt. Changing one update-2 worker loss-input fingerprint in `missing_readback` returns exit 10 at `cohort_inputs`. Changing the restored active sample to the old source digest returns exit 10 at `release_gate`.
