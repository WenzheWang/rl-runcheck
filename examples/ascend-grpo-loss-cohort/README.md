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

## Offline TP2 archive diagnosis

The paired TP2 archive requires a case selection. This selection applies only to
`tp2-admission.json`. Existing TP1 resume diagnosis keeps its current command and behavior.

```bash
rl-runcheck diagnose --exit-policy ci resume-update examples/ascend-grpo-loss-cohort/tp2-admission.json --case healthy
rl-runcheck diagnose --exit-policy ci resume-update examples/ascend-grpo-loss-cohort/tp2-admission.json --case stale
rl-runcheck diagnose --exit-policy ci resume-update examples/ascend-grpo-loss-cohort/tp2-admission.json --case missing
rl-runcheck diagnose --exit-policy ci resume-update examples/ascend-grpo-loss-cohort/tp2-admission.json --case repaired
```

The `healthy` and `repaired` cases return exit 0. The `stale` case returns exit 10 and the
`missing` case returns exit 20. Under the normal exit policy, verdicts return exit 0. A malformed
archive returns exit 2 under either policy.

Each report identifies update 1. The `stale` and `missing` reports identify affected TP rank 1,
show the counts before admission, and recommend the next operator action. RunCheck diagnoses the
saved stages offline. The launcher owns live admission. This archive covers one controlled
restore and one sampled BF16 projection.

## Three consecutive updates and a delayed readback

The [three-update receipt](tp2-late-admission.json) comes from a separate BF16 GRPO run
with TP2 on two Ascend 950DTs. Updates 1 and 2 passed on their first two-rank readback.
At update 3, both ranks had already loaded the current shards when the harness replayed
the actual update-2 readback from rank 1. The launcher rejected that older publication
before the request entered vLLM `_generate_admitted`. While held, the request had zero
native engine entries, zero generated tokens, and zero delivered tokens. A fresh readback from both ranks matched
the update-3 publication. The same request resumed first under policy 3 and returned 32
tokens with 32 logprobs. Each of the three updates produced four rollout rows that the
next actor step consumed once, totaling 128 active loss tokens per step.

The observed admission time was 3.65 ms and 3.12 ms for the two healthy updates and
5.22 ms for the update that required two readbacks. Those measurements cover the
launcher gate in one run on a sampled BF16 projection. The previous receipt was
replayed under controlled conditions. The archive uses fixture-local identifiers and
event order, while retaining the measured counts and gate times.

The checks run against the archived receipt from the checkout or source distribution.
The offline wheel check imports RunCheck from an isolated installation. Both checks reject an accepted old
receipt, a missing or stale rank after reread, early engine entry, nonzero blocked counters,
a substituted request, a stale policy, incomplete logprobs, and duplicate loss consumption.
From a source checkout with the wheel installed, run the sequence test with:

```sh
python tests/test_grpo_loss_cohort.py TP2LateGateTests -v
```
