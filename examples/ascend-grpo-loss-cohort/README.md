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

## TP2 admission before native generation

The [TP2 receipt](tp2-admission.json) records a separate paired experiment. A synchronous verl GRPO
launcher ran Qwen3-0.6B in BF16 with two FSDP2 actor workers and one vLLM-Ascend TP2 rollout on
two Ascend 950DT devices. Both arms restored the same step-1 checkpoint and reused the same
data. The experiment seeded and serialized the four rollout requests in a fixed order.

The actor exporter computed the two expected shards of the first attention output projection
from its full BF16 tensor. The two native IPC workers read back their received and active shards.
Both arms preloaded the same projection from the base checkpoint. In the faulty arm, rank 1
received the new projection and skipped applying it. The gate held the first request before
the caller entered vLLM `_generate_admitted`. Replay through the native loader repaired rank 1.
The gate also rejected when the rank-1 reply was withheld after repair. The request entered
generation only after fresh readbacks from both ranks matched the publisher.

| Control | Active state and gate outcome | Request-generated and caller-delivered tokens while blocked |
| --- | --- | --- |
| Healthy | Both rank digests match. The requests proceed. | — |
| Rank 1 skips the load | Rank 1 still holds its base-checkpoint shard. The gate blocks. | 0 and 0 |
| Rank 1 readback is withheld | Rank 0 matches. The gate waits for rank 1 evidence. | 0 and 0 |
| Both ranks verified after repair | The first released request reports policy 1 and 32 logprobs that match the healthy run. | — |

The two actor workers consumed the same four loss inputs and 128 active response tokens in
each arm. All four rollout token sequences and their per-token logprobs matched across arms.
The healthy first-publication gate took 3.482 ms on one observation. Lookup took 0.518 ms,
rank readback took 2.810 ms and the decision took 0.016 ms. The faulty sequence, including
both denials and repair, took 12.694 ms. The native repair RPC accounted for 5.125 ms.
These timings cover the sampled projection and the instrumented first-publication gate.

The offline regression checks the sanitized receipt without an accelerator.

```sh
PYTHONPATH=src python -m unittest discover -s tests -p test_grpo_loss_cohort.py
```

The raw device trace ties the actor export to the two expected shards. It also matches the
native replies to the trajectories consumed by the actor by request ID. The public fixture
replays the resulting bindings with pseudonymous event and process identifiers. The experiment
probes one projection and the first restored update. The launcher owns the live gate.
