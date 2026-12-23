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

## Replay a coordinator restart

```sh
rl-runcheck diagnose --exit-policy ci --format text publication-roster examples/publication-roster/coordinator-recovery.json
```

The [archive](coordinator-recovery.json) follows two TP2 replicas across two A800 nodes.
While the workers remained alive, a replacement coordinator reopened the same committed
publication revision from the node-local journal. All four earlier readbacks carried the
old publication scope. The saved verification replies identify the reopened
instance and show the rejection before the accepted fresh readback. The
archived freeze command and its acknowledgement bind the current roster and
scope to the committed revision. The completed projection counts stayed at `[2, 2, 2, 1]`
through the stale rejection and advanced to `[3, 3, 3, 2]` after re-verification.

The receipt uses fixture-local identifiers and digests that preserve comparisons.
The wrapper checks archived device projections. RL token generation, delivery, and actual
loss inputs require separate evidence from a native launcher. The offline wheel verifier runs the installed CLI against the archive
supplied from the source distribution or checkout. It checks the stale
coverage and projection delta.

## Native GRPO recovery case

Replay the saved launcher summary with the same CLI:

```sh
rl-runcheck diagnose --exit-policy ci --format text publication-roster examples/publication-roster/coordinator-native-grpo.json
```

A separate [ordinary GRPO run](coordinator-native-grpo.json) used two A800 GPUs with
TP2 and completed three updates. The launcher held vLLM generation while the owned
coordinator process restarted. The recovered coordinator rejected both prior-version
rank readbacks. A paused probe increased the native generation counter by zero and
returned no tokens. The gate then verified fresh readbacks from both ranks against
the publisher's expectations.

The reply to the first normal request admitted after release reported policy 1 and contained 161 tokens.
Its unique trajectory fingerprint matched an actual actor policy-loss input once.
The regular run did not return rollout logprobs for that reply. The measured coordinator
reopen took 114 ms. The complete 1.73 s gate includes the paused control and metric
polls. This controlled, sampled-projection case uses one engine and two ranks.

The CLI checks the saved rejection count, paused generation and delivery, the first
reply's policy, and the actor's matching loss input. It returns 10 at the first
failed check or 20 at the first evidence gap. The saved summary carries the capture
manifest digest. To recompute raw rank digests or independently match the trajectory,
collect the original launcher events. The summary check records no logprob verdict.

## Native apply omission

```sh
rl-runcheck diagnose --exit-policy ci --format text publication-roster examples/publication-roster/a800-grpo-apply-omission.json
```

The [saved summary](a800-grpo-apply-omission.json) comes from a regular synchronous
BF16 GRPO run on two A800 GPUs with TP2. Update 0 matched the publisher on both
ranks. At update 1, the receiving loader skipped one sampled `down_proj` write on
rank 1. Its active bytes matched the immediate pre-write readback and differed
from the current publisher. They also differed from the previous published policy.
The paused requests for the stale-weight and missing-readback controls each
generated and delivered zero tokens. After reapply and both current rank readbacks,
the first normal reply returned 155 tokens under policy 1. Its unique response-token
fingerprint matched one actual finite actor-loss input in the observed window.

The launcher finished training and then encountered a Tempo trace-ID parsing error.
A Linux CPU replay of the original Tempo 2.6.1 WAL reproduced the 31-digit Search
API ID and recovered the span after padding it to 32 digits. The span's joined reply
uniquely matched the first admitted reply by its response-token fingerprint.
The two observation points use different request identifiers. The query adapter
keeps strict widths for OTLP IDs and only pads Search API IDs.
The summary carries both capture and receipt manifest digests. The archive covers
one sampled projection in one TP2 replica. Rollout logprobs remain unverified.
The CLI returns 10 for a failed check and 20 for missing evidence.

## Two-node GRPO publication gate

```sh
rl-runcheck diagnose --exit-policy ci --format text publication-roster examples/publication-roster/a800-grpo-two-replica.json
```

The [archived summary](a800-grpo-two-replica.json) comes from regular synchronous
BF16 GRPO with verl, Qwen3-0.6B, CUDA 12.9, and vLLM 0.24. The four-rank actor
uses FSDP across two A800 nodes. Each node hosts one TP2 rollout replica and uses
its own CUDA IPC path for the sampled weight. The launcher verifies both replicas
against the same full tensor digest before release.

| Control | Native result |
| --- | --- |
| Healthy publication | Readbacks from all four ranks matched the publisher. |
| Omitted write | Replica 1, rank 1 retained the bytes observed immediately before the skipped write. Both rollout replicas generated and delivered zero tokens while held. |
| Missing readback | Replica 1, rank 1 was missing. Both replicas again generated and delivered zero tokens. |
| Reapply | All four ranks matched the current publication. The first policy-1 replies from replicas 0 and 1 contained 170 and 116 tokens respectively. Each response-token fingerprint matched one actual actor loss input. |

The failure windows exercised the launcher entry guard and the native vLLM paused
scheduler. The replay checks the redacted observations and reports the recorded
manifest digest. Recomputing the manifest or individual tensor digests requires
the original captures. This
case covers one sampled projection, one fault placement, and three GRPO updates.

## First loss interruption before sealing

The [redacted directory receipt](a800-first-loss-interruption.json) comes from
synchronous BF16 GRPO with Qwen3-0.6B on two A800 nodes and four GPUs. One TP2
rollout replica ran on each node. Both controls used the same effective training
configuration after replacing the job directory and Slurm job ID.

| Observation | Healthy job 1033115 | Interrupted job 1033251 |
| --- | --- | --- |
| Initial release and first-policy replies | Both TP2 replicas verified, 32 replies | Both TP2 replicas verified, 32 replies |
| Loss rows for actor ranks 0–3 | 8, 8, 8, 8 | 4, 4, 4, 0 |
| Loss verdict | 32 trajectories entered loss exactly once | 12 observed matches, rank 3 missing, full batch unverified |
| Next policy | Published and served requests | Never published, with 0 later entries, 0 replies and 0 reply tokens |

The fault stopped rank 3 before its first policy loss call. Each peer had
recorded its first micro-batch loss by the time of the interruption. This
establishes which loss inputs were observed. It does not establish that the
actor update or optimizer step completed. No subsequent request entered the
recorded engine path, so the interrupted run performed no next-policy generation
or delivery. The exception and partial loss evidence remain visible before and
after the Slurm allocation settles.

The archive replaces runtime and content identities while preserving the
fingerprint matches and rank coverage. The installed-wheel verifier reconstructs
the directory and checks exit 10, verified release, the partial loss evidence
and the settled allocation. See [how to collect a stopped job](../../docs/launcher-update-capture.md#diagnose-native-grpo-restart-publication)
for the original directory workflow.

### All four ranks observed before sealing

The [all-rank snapshot](a800-all-ranks-unsealed-loss.json) covers a separate
interruption under the same four-card GRPO recipe as healthy job 1033115.
The effective configuration matched after replacing the job directory and
Slurm job ID. In job 1033879, each actor rank recorded four rows in its first
micro-batch. RunCheck matched 16 of the 32 initial-policy replies to observed
loss inputs. The fault stopped the actors before their second loss call.
The initial release remained verified. The next policy was never published,
and the run recorded zero subsequent request entries, replies and reply tokens.

The dependent Slurm job 1033881 automatically saved the unsealed snapshot
before settling the bill. Diagnosis exited 10 because the launcher stopped.
It retained the partial loss verdict and all sixteen row matches before and
after settlement. The offline wheel replays the redacted archive.

The CPU regression also uses the earlier redacted interruption to test missing
loss completion, policy mismatch and repeated consumption. Missing completion
alone exits 20, including when every rank is represented. A confirmed policy
mismatch or duplicate trajectory exits 10 even if other rows remain incomplete.

### Batch shell hard exit

The [redacted hard-exit archive](a800-hard-exit-unsealed-loss.json) pairs the
same healthy run with another four-A800 run using the same effective GRPO
configuration. The launcher stopped its own Slurm batch shell with SIGKILL
after all four actor ranks recorded their first micro-batch. Slurm recorded
signal 9 on both allocation components. The batch shell left no `exit.tsv`.

The dependent job archived the directory before adding the bill. RunCheck
verified the initial release and matched 16 of the 32 initial-policy replies
to actual loss inputs, four per rank. All four ranks had partial evidence,
and the first loss never sealed. The healthy run sealed all 32 inputs and
published the next policy. The interrupted run had no next publication and
recorded zero subsequent engine entries, replies, or reply tokens.

Before the Slurm rows were added, diagnosis exited 20 for missing evidence.
After settlement it exited 10 for the confirmed scheduler termination, with
the same release and partial-loss observations. The settled allocation was
1,004 A800 card-seconds. The source, sdist, and installed wheel regressions
check this archive and exercise missing exit records, JSONL tails and damaged
interior records with controlled inputs.

## Ascend TP2 replica comparison

```sh
rl-runcheck diagnose --exit-policy ci --format text publication-roster examples/publication-roster/ascend-replica-scale.json
```

The [paired archive](ascend-replica-scale.json) uses Qwen3-0.6B in BF16 on one
Ascend 950DT host. Native vLLM-Ascend engines run two and four TP2 replicas
with the same checkpoint, sampled projection and fixed request. Each rank
reads its active shard from NPU memory. The publisher computes the expected
digests independently of the workers.

In both arms, replica 1 rank 1 retained the previous digest after a
controlled omission of one native weight write. A separate check withheld
that rank's readback. The loopback gate kept every replica closed in both
cases. It recorded zero engine entries, unchanged native generation
counters and zero delivered tokens. Fresh matching readbacks from every
rank reopened the gate. Each replica then generated and delivered eight
tokens on its first request.

| Replicas | 950DT cards | Reapply | Final complete readback | Stale observation to reopen | Reopen to all first replies and counters | Container card-hours |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 15.3 ms | 3.1 ms | 2090.0 ms | 195.4 ms | 0.101 |
| 4 | 8 | 17.2 ms | 4.1 ms | 2105.4 ms | 219.7 ms | 0.265 |

The reopen interval includes two deliberate counter-observation windows
of at least one second each. The reply measurement waits for every replica
and for the counters to confirm the result. Total device time across both
arms and two failed attempts was
0.579 container card-hours and
1.389 reserved card-hours.
Container time includes engine startup. Reservation time counts all eight
devices held between arms and during the failed attempts.

This was a single paired, same-host rollout experiment. Production
launcher latency, optimizer and actor-loss behavior, and traffic already
in flight are outside its measured scope. The CLI reads a redacted
summary. Independently recomputing the shard digests requires the
original rank and publisher observations.

## Two-node GRPO rollout worker restart

Use `rl-runcheck diagnose --exit-policy ci capture JOB_DIR` with the original
[trainer job directory](../../docs/launcher-update-capture.md#diagnose-native-grpo-restart-publication)
to verify the release and identify the rejected worker. The paired archive also
includes the actor loss joins and allocation records.

```sh
rl-runcheck diagnose --exit-policy ci --format text publication-roster examples/publication-roster/a800-grpo-worker-restart.json
```

The [paired archive](a800-grpo-worker-restart.json) uses synchronous BF16 GRPO
with verl, Qwen3-0.6B, CUDA 12.9 and vLLM 0.24. The healthy and recovery runs
each used four A800s over two nodes, with one native TP2 rollout replica per
node. Both runs used the same effective configuration and sampled publication.

| Stage | Observed result |
| --- | --- |
| Healthy publication | Both ranks of each replica verified the sampled BF16 projection. |
| Worker restart and late receipt | Both workers in replica 1 were replaced. An injected receipt from its retired rank 1 had the same update and sampled digest as the new rank 1. The late check accepted only current rank 0. |
| Held before restart and after the late receipt | The paused native scheduler and launcher guard kept both replicas closed. Native counters stayed fixed within each window and both replicas generated and delivered zero tokens. |
| Fresh reapply and release | The trainer republished the same update. All four current readbacks passed. The first batch in each arm contained 32 distinct replies, each matched to exactly one actual actor-loss input. |

Healthy gate times were 0.104 s and 1.583 s by replica. Recovery gate times
were 52.740 s and 54.459 s. The target engine rebuild took 45.091 s and the
trainer's republication and gate took 6.021 s. The gate includes waiting for
the peer and the intervals overlap. Slurm allocation totals were 4,944
A800 card-seconds (1.3733 card-hours), including the two-card preflight and
the first four-card attempt that failed before the Ray rollout actor started.

The replay checks redacted observations from this controlled fault on one sampled
projection at update 0. Each arm sampled its own trajectories and the joins
are within each arm. The measurements cover the full recovery procedure.
See the [evidence contract](../../docs/evidence-contract.md#native-grpo-worker-restart-receipt)
for the receipt and exit behavior.
