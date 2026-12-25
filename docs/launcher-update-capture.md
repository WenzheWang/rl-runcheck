# Capture a live rollout update

Use one attempt-owned directory to retain the actor export, the payload actually written into the IPC buffer, the post-load worker weight, and the first two newly scheduled requests. The launcher records a token trajectory when each captured request returns. After the training parent reaches a terminal state, join its Slurm export with the update evidence and run the audit on CPU.

The current collector targets synchronous, co-located BF16 Qwen3, one GPU, native rank-local vLLM weight loading, and a dense parameter whose name is identical at the actor and rollout boundaries. Bind the exact runtime source before adding hooks elsewhere.

## Hook placement

| Boundary | Where to call the collector |
| --- | --- |
| Actor export | Pass the full-weight iterator through `launcher_capture.actor_weights` for the selected numbered update. The selected tensor is fingerprinted in the worker's BF16 representation before transfer. |
| IPC sender | Enclose the native sender in `launcher_capture.sender` using the same step. Call `record_transfer` after the selected slice has been copied into the send buffer and before that buffer can be reused. The wire receipt stores the actual byte digest, dtype and shape. |
| Inference receiver | Pass the update step through the native update RPC. Call `activate` after the real receiver finishes loading and post-processing. It fingerprints the live parameter and records the execution-side policy association on the actual model runner. |
| First requests | For each new request, carry the initiating server's request and step through sampling metadata using `mark_request`. The worker looks at actual scheduled requests and samples the active weight just before the first execution. A missing or foreign marker invalidates first-request coverage. After completion, pass the observed prompt and response token IDs to `record_trajectory`. |

Set `RUN_CHECK_CAPTURE_DIR` to a private, precreated attempt directory. The emitter creates a new subdirectory for each update and writes one immutable file per event. Task-specific hooks must retain worker and step ownership during publication. Source and attempt identities belong with the run's effective configuration and original artifacts. For device or framework changes, first confirm actual routing and use clean, fault, and repaired controls.

## Inspect a capture while training runs

Point the CPU inspector at the attempt's update-capture directory and pass the decimal job ID of the training parent. Each invocation reads the numbered update directories once. It uses the same launcher receipt validation as the terminal audit and can run wherever the saved files are readable. It leaves the attempt directory and training job untouched.

```sh
rl-fault-proxy inspect-launcher-capture CAPTURE_DIR --job-id TRAIN_PARENT_ID
```

![The launcher publishes immutable receipts for CPU inspection and terminal audit. The optional gate benchmark checks the actual inputs at each trainer rank before comparing whole-step and weight-update timing.](launcher-evidence-flow.svg)

The `launcher-capture-inspection/v1` JSON report includes `job_id`, status `counts`, and `updates` ordered by numeric `step`. Each update includes its status and reports `first_boundary` and `diagnosis` where available.

| Status | Meaning |
| --- | --- |
| `aligned` | The required receipts are present and agree. |
| `mismatch` | The required receipts are present and disagree. |
| `pending` | Required receipt files are still missing. An early discrepancy stays pending until all required files arrive. |
| `invalid` | A receipt is malformed, has a foreign identity, or records a first-request coverage error. |

The command exits with code 0 when the scan is empty or contains only aligned and pending updates. It exits with code 1 for a mismatch when there are no invalid updates, and with code 2 for invalid evidence or a scan or input contract failure.

The report sets `accounting` to `"deferred"` independently of the exit code. The inspection uses saved files and requires no live Slurm access. After the training parent reaches a terminal state, use the terminal audit below to join the same evidence with its accounting export.

### Diagnose a saved directory

The RC2 and RC3 CLI accepts a capture root containing `update-00000000/`-style directories or an attempt directory with one direct `update-capture/` child. RunCheck reads job identity from `plan.json`. It asks for a step when several are present and rejects mixed job identities. It leaves the directory untouched.

```sh
rl-runcheck diagnose --format text capture ./run-output
rl-runcheck diagnose --format text capture ./run-output --step 20
```

Use `--job-id` to require a particular whole-job ID. If no plan has arrived, supply both the job ID and step to request a pending result. For a partial update, the report lists missing files. With JSON output, `capture_missing` lists those files and `observed_update.step` identifies the selected update. Exit status 0 means a report was produced, including when it reports a fault or missing evidence. Exit status 2 means the directory or selection could not be resolved.

The RC3 candidate also accepts `diagnose --exit-policy ci capture …`. [CI exit codes](quickstart.md#use-the-verdict-in-ci)

Directory discovery checks every available plan for job identity. A single-step diagnosis reads
the selected update's tensor receipts and trajectories. When the loaded worker bytes disagree
with the current transfer and its requests used those loaded bytes, it also checks the immediately
preceding update for a verified matching readback. Each receipt's digest comes from the same
bytes used to compute the verdict. Use `inspect-launcher-capture` to review all updates together.

### Diagnose native GRPO restart publication

Point `capture` at the saved trainer job directory or its `update-capture` child.
The RC3 candidate reads native release files and phase markers directly. Before
the first publication markers or numbered updates arrive, it can also inspect a
launcher directory named `job-JOB_ID` with a `driver-phase` file and an optional
`exit.tsv` containing that job ID.

```sh
rl-runcheck diagnose --exit-policy ci capture ./job-1024915 --job-id 1024915 --step 0
```

| Available evidence | Result with `--exit-policy ci` |
| --- | --- |
| Launcher phase and matching nonzero exit | Exit 10. Report the recorded phase and launcher code, and identify the relevant node, placement, driver or training log. |
| Driver phase with no exit or publication receipt | Exit 20. Check the scheduler and wait for publication or collect the launcher exit record. |
| Zero launcher exit with no publication receipt | Exit 20. Collect the publication and TP readback records. |
| One or more native publication markers | Inspect publication and rank readbacks using the rules below. |

The launcher phase records entry into a phase. Use the named log to investigate a
nonzero exit and use `sacct` or `squeue` for live scheduler state.

The report checks the two replica publication scopes, each TP rank's native readback,
the release markers, and, for a recovery arm, the held windows and late receipt
rejection. A recovered run shows both the verified current release and the
previous rejection's replica, TP rank, update, and next safe check.
`capture_missing` identifies absent native receipts.
CI exits 0 for a verified release, 10 for a conflicting scope or observed bad
check, and 20 for missing publication evidence.

A launcher that saves a single-job `grpo-job-receipt.json` beside `driver-phase` supports
the full check through `capture JOB_DIR`. The launcher collects this receipt from the saved
release gates, actual rollout replies and loss inputs. The synchronous A800
first-update hook writes the receipt after the actor update returns and before the trainer
publishes the next policy. The actual loss observer stamps each record with the
Slurm parent, actor step, publication ID and distributed rank. An exit after capture
keeps verified loss and publication alongside the nonzero launcher exit.

If the synchronous first actor update ends before capture, collect the update-bound
loss rows from the stopped job with `--first-actor-step 1`. This marks a newly
saved snapshot as unsealed. The report keeps the verified publication and shows
the observed loss rows for each rank and any missing ranks. The whole batch
remains unverified even when all ranks contributed rows. A confirmed policy
mismatch or repeated consumption still fails the check. A confirmed failure or
nonzero launcher exit returns 10. Missing loss evidence alone returns 20.

The directory collector still supports older receipts from the final initial-policy
reply through the first next-policy entry. A missing boundary in those archives
leaves loss evidence incomplete. A dependent `afterany`
job updates the same receipt once both Slurm allocation components are available.

```sh
# For older capture streams, after the trainer and observer have written their records
python -m rl_fault_proxy.grpo_job_receipt "$RUN_DIR" --job-id "$JOB_ID"

# For a stopped job with explicit first-actor-step events and no sealed receipt
python -m rl_fault_proxy.grpo_job_receipt "$RUN_DIR" --job-id "$JOB_ID" --first-actor-step 1

# In the dependent job, after the allocation ends
sacct -X -n -P -j "$JOB_ID" -o JobID,State,ExitCode,ElapsedRaw,AllocTRES > "$SACCT_EXPORT"
python -m rl_fault_proxy.grpo_job_receipt "$RUN_DIR" --job-id "$JOB_ID" --sacct "$SACCT_EXPORT"
rl-runcheck diagnose --format text --exit-policy ci capture "$RUN_DIR"
```

Use one writer per job directory. A dependent Slurm job can collect an unsealed
snapshot after the trainer exits, then settle the allocation once the terminal
components are available. The collector preserves an existing sealed first-step
receipt. The dependent job can also settle the bill for a startup failure. An empty
or incomplete Slurm export leaves the bill deferred. Repeat settlement when both
terminal component rows are available. `capture` reads the saved snapshot offline.

After a hard exit, the allocation dependency can collect the unsealed snapshot
even when the launcher could not write `exit.tsv`. An unterminated JSONL tail
records missing evidence. A malformed newline-terminated record identifies a
failed capture check by filename and line. Collection retains
the other validated events, the sampled release readbacks and the observed rank
loss rows. The report keeps those observations when the terminal Slurm records
arrive and identify a failed component of the same parent allocation.

For older directories pass the matching
[A800 worker restart receipt](../examples/publication-roster/README.md#two-node-grpo-rollout-worker-restart).

```sh
rl-runcheck diagnose --format text --exit-policy ci capture ./job-1024915 \
  --restart-receipt ./restart-summary.json
```

Use the saved directory and receipt from the same capture. A receipt from another
parent or a different release cannot confirm loss for this job. If you replay a
redacted archive, both inputs must use the same redacted identities. The CLI
matches each replica's release gate and worker identities before comparing the
first delivered trajectories with actual actor loss rows. The recovery archive
reports the first rejected stale receipt, the verified release, and 32 of 32
trajectories consumed exactly once. A conflicting supplied loss receipt returns
10. A supplied receipt without enough loss evidence returns 20. The report
retains the publication verdict in both cases.

The Slurm bill sums allocated cards times elapsed seconds for both components of
the selected parent. The recovery job `1024915` used 1,616 card-seconds.
Missing or nonterminal components leave the bill deferred and the diagnosis
usable. A conflicting bill is reported separately. Rerun with the settled
receipt to fill in cost. The paired receipt replay remains available for the
total across the full experiment.

### Compare full and targeted worker readback

Capture the live replica and TP worker identities before reading weights.
Bind the roster and each readback to the same publication and attempt. When a
retired worker returns the expected digest, the roster check still identifies
the old identity. Replace that rejected observation with a fresh readback
of its slot. Keep the other observations only while their publication and
live identities match. The launcher owns the final gate and first-request
admission.

For a timing comparison, start both arms from the same checkpoint and replay
the same training tokens. Verify the trajectories and their occurrence
counts in actual actor loss, and score the same held-out questions with
the resulting policy. An A/A repeat measures differences that can occur
when the diagnostic policy stays fixed. Report the reread latency, the
time until both replicas release, and the billed device seconds including
failed attempts and retries. A smaller readback set is a measurement of
work performed. The paired release and allocation records support separate
claims about time saved.

#### Optional evaluator startup check

A launcher can run a synthetic evaluator check once in the rollout server
process that will issue the diagnostic decision. Give the check a separate
probe identity and keep the result outside the publication receipt. If startup
warmup is enabled, verify that it finished in the same process and attempt
before the live decision. Each attempt still needs current worker readbacks
and the normal release checks before admitting generation.

Four crossed pairs used one A800 node with four GPUs and two TP2 rollout
replicas. Each run used Qwen3-0.6B BF16, the same initial checkpoint, 96 fixed
training trajectories across three updates, and the same 16 held-out questions.
A retired worker supplied the stale receipt in each arm. The fixed arm reread
both ranks on the affected replica. The warm arm used startup warmup and reread
only the affected rank. Deltas are warm minus fixed. Negative times are faster.

| Pair order | Startup warmup (ms) | Fault-to-both-release delta (ms) | Whole-job delta (GPU-s) |
| --- | ---: | ---: | ---: |
| Fixed → warm | 211.71 | −85.51 | −40 |
| Warm → fixed | 273.33 | −4.18 | +24 |
| Warm → fixed | 214.38 | +37.89 | −12 |
| Fixed → warm | 212.92 | +4.81 | +24 |

The combined warm and targeted-reread path released earlier in two pairs and
later in two. Whole-job GPU time also fell in two pairs and rose in two. One
12 GPU-second saving matched the variation of a repeated fixed-policy control.
Startup warmup remains optional. The four pairs compare two recovery paths,
so they establish the behavior of the combined change on this workload.
Reward changes were confined to two questions that also flipped during the
fixed-policy repeat.

To isolate startup warmup, keep the evaluator and rank-reread policy fixed.
Compare cold and warm calls in both execution orders. Record the evaluator
call separately from the two replica rendezvous. Measure each replica's wait
at each rendezvous and time to wake. Use the last release as the joint finish
and avoid adding overlapping wait intervals from the two replicas. Count
startup, failed attempts, and retries in billed parent GPU time.

#### Hold targeted reread fixed

Two further crossed pairs used the same four-GPU layout, inputs, and receipt
fault. Both arms ran the same evaluator and reread rank 1 on the affected
replica. Only the startup check changed. Receipts recorded a first module load
in the cold arm and a completed prewarm in the same diagnosing process in the
warm arm.

| Pair order | Startup warmup (ms) | Online Evaluate, cold / warm (ms) | Release delta (ms) | Whole-job delta (GPU-s) |
| --- | ---: | ---: | ---: | ---: |
| Cold → warm | 212.83 | 312.80 / 0.71 | −251.92 | +4 |
| Warm → cold | 274.23 | 284.87 / 0.77 | −285.97 | +12 |

The late-receipt and fresh-readback rendezvous contribute about 102–104 ms on
the last-releasing replica in these four runs. In the cold arm the other
replica spent 302–405 ms at the late-receipt rendezvous. In the warm arm the
largest wait there was 101–117 ms. These waits include peer arrival skew and
file polling. Some of that wait overlaps diagnosis in the other replica.
The startup check shortened post-fault release in both pairs. The two billed
GPU increases keep the check optional for this workload.

#### Compare same-host rendezvous notifications

Two counterbalanced pairs on one four-GPU A800 node kept the two TP2 replicas,
Qwen3-0.6B BF16 checkpoint, 96 training trajectories over three updates,
16 held-out questions, evaluator warmup and targeted rank-1 reread fixed.
The only switch was 100 ms file polling versus Linux file notifications at
the late-receipt check and the fresh-readback confirmation.

| Pair order | Late check, poll → notify (ms) | Fresh confirmation, poll → notify (ms) | Both replicas released earlier (ms) | Billed GPU-s, poll → notify |
| --- | ---: | ---: | ---: | ---: |
| Poll → notify | 102.03 → 18.90 | 102.57 → 6.29 | 168.66 | 1,620 → 1,612 (−8) |
| Notify → poll | 101.74 → 19.31 | 102.11 → 2.54 | 147.92 | 1,576 → 1,588 (+12) |

The first two time columns are the largest local replica waits at each
rendezvous. They can overlap, and their maxima can belong to different
replicas. Measured from the last arrival at fresh confirmation, the wait for
both replicas to continue fell from 102.09 to 2.11 ms and from 77.46 to
1.72 ms. Same-host notification shortened release in both pairs. Whole-job
GPU seconds moved in opposite directions. The first poll job completed the
training and validation but failed in a post-run reader. Its full allocation
is included, and the saved receipts were verified on CPU.

All four arms generated and delivered zero new tokens while blocked. The
first trajectory from each replica entered the actual loss exactly once.
The event arms each scored 0.125 lower on the 16 questions, with only one
question flipping in both pairs. That question also flipped in an earlier
repeat of the same recovery policy. Final sampled weights differed, and
the original jobs did not save final checkpoints. This observation alone
cannot attribute the reward difference to the notification mechanism.

A follow-up pair saved both step-3 actor checkpoints and reloaded each one
in two fresh validation-only processes against the same 16 questions.
The poll checkpoint scored 9/16 at training end and 9/16 and 9/16 after reload.
The event checkpoint scored 8/16 at training end and 9/16 and 9/16 after reload.
The two fresh replays of each checkpoint produced identical outputs and
scores. Across checkpoints the means matched, while one question improved
and one regressed. The four sampled rollout rank readbacks for each checkpoint matched its
training-end publication in every replay. The original two pairs used
different final policies and are outside this replay.
A fresh validation process changed scores despite restoring the same
checkpoint. The observed reward differences do not establish a quality
effect from changing the notification mechanism.

Use file notifications only when both writers and listeners are on the same
host and the notification mechanism sees their atomic publication. Register
the watcher, reread current state, and then wait for changes. A notification
wakes the waiter. The RunCheck gate still checks both replicas and their
current attempt and update, including the fresh readbacks. Missing or stale
evidence keeps admission closed. [Linux inotify behavior](https://man7.org/linux/man-pages/man7/inotify.7.html)

#### Reuse the existing publication lifecycle across hosts

Start with two A800 nodes and one TP2 replica per node. Keep weight transport,
checkpoint, requests, worker roster, and gate behavior fixed. Compare the
100 ms polling baseline with an asynchronous Ray coordinator at the same two
rendezvous. Record local wait durations and the coordinator's time to the last
release. Retain zero generation, zero delivery, the first requests' policy
versions, exactly-once loss consumption, and billed parent allocations
including failed attempts and retries.

On a compatible verl Checkpoint Engine path, map `WeightUpdateTicket`'s
`wait_published()` and `wait_committed()` to the publication and installation
stages. Gate release still requires independent per-rank readbacks and the
current worker roster. The frozen colocated run used the `naive` backend and
did not expose ticket methods. Use that backend's existing update callbacks
if reproducing on the frozen runtime. Reuse vLLM's pause, weight update and
resume events as additional timing anchors where the pinned version exposes
them. [verl Checkpoint Engine](https://github.com/verl-project/verl/blob/main/verl/checkpoint_engine/base.py) · [vLLM weight updates](https://docs.vllm.ai/en/stable/training/weight_updates/)

Bind acknowledgments to run, attempt, update, stage, membership generation,
replica, and worker incarnation. Persist scoped receipts, make repeated
acknowledgments idempotent, and reconstruct state from durable evidence after
an actor restart. Test delayed, duplicate, out-of-order, missing, and retired-worker
acknowledgments before admitting new requests. Keep Ray in the launcher so the
offline RunCheck reader retains its standard-library install.
[Ray actor synchronization](https://docs.ray.io/en/latest/core/patterns/actor-sync.html) · [Ray actor recovery](https://docs.ray.io/en/latest/core/fault-tolerance/actors.html)

Reuse RL-Insight to join timelines by run, update, and request. For a deployment
on slime/SGLang or Ascend, map its native publication and apply events to the
same receipt boundaries, then measure independently. For low-precision
updates, compare reloaded and cold-loaded weights, derived state and fixed-token
logprobs using the same checkpoint. [RL-Insight](https://github.com/verl-project/rl-insight) · [slime engine groups](https://github.com/THUDM/slime/blob/main/docs/en/advanced/sglang-config.md) · [vLLM-Ascend RL](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/user_guide/feature_guide/rl.html) · [vLLM reload-safe weights](https://github.com/vllm-project/vllm/blob/main/docs/contributing/model/weight_reload.md)

### Diagnose a saved rollout admission probe

The development CLI also reads the legacy, single-server colocated verl and vLLM admission
probe from a saved `run-JOB_ID` directory. Pass the explicit job ID and update step 2.

```sh
rl-runcheck diagnose --format text --exit-policy ci capture ./run-42 --job-id 42 --step 2
```

Use a settled archive with `guard/events/PID.jsonl` files and the run's `checkpoint.sha256`.
A standard numbered update or an `update-capture` child selects the launcher checker,
which reads its own receipts independently of any guard sidecar.
The adapter checks the job directory name, process IDs, increasing event timestamps, the
supported server candidate digest, the step-1 checkpoint observations and the step-2 trainer,
server and actor worker events. It validates the checkpoint manifest entries and hashes the
manifest and event bytes it reads. Checkpoint tensor verification and Slurm job attribution
require their original artifacts.

The versioned JSON object `admission_capture` uses `rollout-admission-capture/v1`.
A failed pause needs the server's observed failure and the trainer's corresponding rejection.
For that probe, `old_request.engine_generated_tokens` is the cumulative engine stream count.
`old_request.delivered_tokens` is the separate final Ray response count for the same call.
An absent delivery observation yields JSON `null` and reads as unknown in text. The failure
observations include whether the pending and failed pause states rejected fresh requests,
native generate and resume counts, and the observed optimizer and publication coverage.
The recovery observations cover server pause confirmation, worker loss, optimizer and
publication, and the controlled first request's step, four tokens and four logprobs.

| CI exit | Admission capture result |
| --- | --- |
| 0 | The trainer and server record a confirmed pause and the subsequent update, with no recorded fault pair. |
| 10 | Complete evidence identifies a failed pause or admission check. |
| 20 | Evidence is incomplete. An already observed pause failure remains visible in `observed_boundary`. |
| 2 | The layout, scope, or supplied event or manifest data is invalid. |

The diagnosis concerns the captured Ray request path. Scheduler request termination and
worker tensor equality require independent observations.

### Measure single-step diagnosis

Install a development wheel and use its Python and CLI to time the selected-step check.

```sh
.venv/bin/python scripts/benchmark_capture.py --cli .venv/bin/rl-runcheck --out capture-benchmark.json
```

The script times the final step in synthetic directories containing 1, 10, and 100 complete updates. It rotates the order, validates the selected step and verdict on each run, and reports samples and medians separately for the inspection function and the installed CLI, which includes process startup and JSON output. The benchmark warms the local file cache. Shared storage, larger receipts, and live launcher writes can change the results.

Before selective receipt reads, the installed development wheel produced these baseline medians on Intel macOS 15.8.1 with CPython 3.12.13 across 21 measured repetitions per size after three warmups. Each synthetic update contained one request and seven JSON receipts.

| Saved updates | Inspection function | Installed CLI |
| ---: | ---: | ---: |
| 1 | 1.24 ms | 87.58 ms |
| 10 | 11.80 ms | 97.78 ms |
| 100 | 117.05 ms | 204.92 ms |

Inspection time grew with directory size despite selecting only the final step. CLI startup and output account for much of the observed time on the smallest directory.

### Measure live admission overhead

Run both modes from the same checkpoint on the same devices. Freeze the prompt and response tokens by request slot. Sort the received sample keys by slot before the existing length partitioner, then verify the samples, response mask and valid-token advantages that reach each trainer rank. The ungated control retains native weight loading, the KV wake and the prefix-cache reset. The gated arm additionally pauses admission, reads back the weights on each rank and waits for both rollout replicas.

The four-A800 measurement used Qwen3-0.6B BF16 synchronous GRPO with two TP2 rollout replicas. Four cold starts ran in gate-on, gate-off, gate-off, gate-on order. Each order matched all 10 updates and all 320 prompt–response pairs at their actual trainer ranks. Timing uses steps 2–10 of each order and weights the two crossover blocks equally. Steps within a run are repeated observations. The sampled policy-weight digests match at the first publication of each block and differ at later publications.

| Timer | Gate off | Gate on | Mean increase | On-first / off-first |
| --- | ---: | ---: | ---: | ---: |
| Full training step | 19.681 s | 19.894 s | 212.8 ms (1.08%) | 1.57% / 0.59% |
| Weight update | 2.107 s | 2.227 s | 119.6 ms (5.67%) | 4.80% / 6.56% |

All 18 steady-step pairs increased the weight-update time, by 58–227 ms. Generation timing accounted for much of the difference between the two orders in the full-step measurement. Reconstructing the last replica's release with wake times from the ungated run or from the gated run alone estimated 116–125 ms on the publication critical path, or 0.59%–0.63% of the estimated ungated replay step. The fixed-token sampler runs in both arms. Free sampling can change the step denominator, so use the absolute cost and both run orders when comparing recipes.

### Export a diagnostic record for one update

A caller that needs the shared diagnostic envelope can select a single numbered update.

```sh
python -m rl_fault_proxy.diagnostic_evidence launcher CAPTURE_DIR --job-id TRAIN_PARENT_ID --step STEP
```

The launcher adapter reports the observed boundary, next check, and, when measured, the underlying bundle digest. It reports receipt mismatches as `blocked`, incomplete updates as `awaiting_evidence`, and invalid receipts as a provenance check. The output identifies the checked update, defers accounting, and leaves the scheduler state and root cause unknown. Keep original token trajectories and request identifiers in the attempt directory.

## Audit a terminal receipt

Export the exact Slurm parent with `sacct -X -P` and columns `JobIDRaw,State,ElapsedRaw,AllocTRES,Start,End,ExitCode`. Pass the parent's decimal job ID explicitly.

```sh
rl-fault-proxy check-launcher-update CAPTURE_DIR/update-00000001 \
  --sacct PARENT_ACCOUNTING.psv --job-id TRAIN_PARENT_ID \
  --previous-update CAPTURE_DIR/update-00000000
python scripts/audit_launcher_capture.py CAPTURE_DIR \
  --sacct PARENT_ACCOUNTING.psv --job-id TRAIN_PARENT_ID
```

The checker compares actor, transfer, loaded worker bytes and request-time weights and policy association. The same request IDs bind the two trajectories. For a BF16 wire tensor, its raw digest also has to agree with the normalized transfer receipt. The parent accounting reports allocated GPU seconds. A policy mismatch at first execution is distinct from a mismatch in the sampled weight. A publication with no subsequent rollout reports missing requests.

The audit returns a first boundary and preserves separate incomplete-evidence and allocation results. A single sampled parameter and two requests define the scope of this receipt. Keep original payload fingerprints, request tokens and private paths in the attempt directory. Use the output digests and token counts for aggregate reporting.

## Audit an attempt for replay

Run the attempt audit when the launcher has stopped and the Slurm parent accounting is available. Pass the attempt directory even if the job failed before creating it. Supply any saved replay inputs from inside the attempt directory. The checkpoint reference is a small record that identifies the checkpoint.

Use a settled archive with no writers changing its receipt files. The operator supplies the attempt root. Replay files and capture entries inside that root use regular files and directories.

```sh
rl-runcheck audit-launcher-attempt ATTEMPT_DIR --job-id TRAIN_PARENT_ID \
  --sacct PARENT_ACCOUNTING.psv --config ATTEMPT_DIR/effective-config.json \
  --checkpoint-ref ATTEMPT_DIR/checkpoint-reference.json --replay ATTEMPT_DIR/replay.md
```

The report assigns the Slurm allocation once to the training parent. The capture findings describe the saved rollout updates separately. A failed parent can contain fully observed earlier updates. A launcher failure before the first capture can still have a settled bill.

Exit 0 means the requested replay evidence is complete, 20 means evidence is missing or still pending, and 10 means the report identifies invalid evidence. Rejected command inputs exit 2. The digest of a checkpoint reference or replay instruction binds the saved file. A custodian must still verify the checkpoint and reproduction, match a healthy control, and establish eligibility before admitting a case into a blinded evaluation.

## Distinguish stale weights from a stale policy marker

The batch auditor automatically supplies the adjacent previous update. A single-update audit can supply it with `--previous-update`. A stale worker diagnosis requires that the actor and normalized IPC receipt agree on the current weight, the loaded worker weight differs from that expected value, and the request-time reads agree with the loaded worker. The loaded bytes must also match a verified preceding update of the same parent job, worker and sampled parameter. The audit records the supporting prior bundle digest. When the earlier snapshot cannot establish that match, the diagnosis remains a worker weight mismatch.

An isolated policy marker mismatch has matching actor, transfer, worker and request-time weight receipts. A request-time weight change after a healthy post-load readback is reported as request weight drift. These diagnoses retain the existing first boundary and pass/fail status.

A terminal single-GPU parent can fail after recording a complete, matching earlier update. The checker can still use that update as the prior worker snapshot and reports the failed parent separately.
