# Replay the first training update after a checkpoint restore

Two Qwen3-0.6B BF16 jobs on a single A800 each restored their original step-50 checkpoint using synchronous verl V1. Each finished exactly one update at step 51. The collector observed the normal checkpoint loader, the TransferQueue rollout and trainer records, the inputs fed to the actor or critic loss, and the sampled AdamW state before and after the optimizer call.

| Receipt | Validated trajectories | Valid response tokens | Worker loss | Sampled optimizer state |
| --- | ---: | ---: | --- | --- |
| [GRPO](grpo.json) | 32, from 8 groups at policy 50 | 6,744 | 8 actor micro-batches | 8 actor entries advanced from 50 to 51 and all 8 sampled parameter digests changed |
| [PPO](ppo.json) | 32, from 8 groups at policy 50 | 3,909 | 8 actor and 1 critic micro-batch | 8 entries per role advanced from 50 to 51 and all sampled parameter digests changed |

Each receipt uses opaque labels in place of original checkpoint paths, sample IDs and tensor digests. The restored checkpoint identity comes from the observed loader path, which was verified against the expected read-only artifact before projection. Worker loss rows have no sample IDs. RunCheck compares their counted input signatures with dispatch. It checks rollout against dispatch by sample ID and policy; rollout token content was not independently captured in these receipts. Labels from different receipts have no shared meaning.

## Replay with the installed development wheel

From the source distribution, run both commands with the installed `rl-runcheck`:

```sh
rl-runcheck diagnose --format text --exit-policy ci resume-update examples/a800-resume-update/grpo.json
rl-runcheck diagnose --format text --exit-policy ci resume-update examples/a800-resume-update/ppo.json
```

Expected result: exit `0`, `worker_observed`, last verified stage `commit`. To emit JSON, omit `--format text`. The installed-wheel suite creates independent negative copies for duplicate IDs, stale rollout policy, worker mask or denominator mismatch, and missing evidence. Confirmed mismatches exit `10`. A missing observation exits `20` under the CI policy.

## Receipt scope

The expected groups come from the recorded prompt dispatch and the rollout group size. The configured checkpoint step sets the expected policy for the first synchronous rollout and the expected next update. Both roles in PPO must restore before the update and then consume the same declared cohort. For each role, the loss denominator must equal the sum of active response tokens across its micro-batches on this single data-parallel rank. Separately recorded commit mask ranges let the replay recompute each sample's count and check the committed mask against dispatch.

The single-rank replay compares observed input and optimizer evidence from the first update. The uninterrupted historical step is a cohort-level control. The raw checkpoint, tensor values, sample IDs and device logs stay at their source.

## Two-rank fixed-input comparison

The continuous and restored arms used BF16 FSDP2 on two A800s. The continuous arm saved the native two-rank checkpoint at step 50 and captured the step-51 trajectories, model inputs, masks and rewards just before old-logprob computation. The restarted arm restored model, optimizer, scheduler, RNG and dataloader state and replayed that batch before the native scoring, loss and optimizer calls. The fixed inputs control the training comparison. The run does not measure whether rollout would regenerate the same responses.

| Receipt | Actual loss rows, ranks 0 and 1 | Effective tokens, ranks 0 and 1 | Global loss denominator | Result |
| --- | --- | --- | ---: | --- |
| [GRPO continuous and restored](dp2-grpo.json) | 16 + 16 | 3,756 + 3,440 | 7,196 | The actor used all 32 sample IDs once in each arm |
| [PPO continuous and restored](dp2-ppo.json) | 16 + 16 per role | 2,262 + 2,280 per role | 4,542 | The actor and critic each used all 32 sample IDs once in each arm |
| [GRPO rank-1 duplicate](dp2-grpo-duplicate.json) | 16 + 16 | 3,756 + 3,440 | 7,196 | Rank 1 repeated one ID and dropped another with the same token count |

On each healthy rank, all eight sampled AdamW entries advanced from 50 to 51. Their corresponding parameter samples changed under the update. Before the step, corresponding ranks in both arms had matching sampled parameters and learning rates. At loss entry the probe recorded each sample slot after rank and micro-batch splitting. RunCheck sums the local active tokens and checks the resulting global denominator against every recorded loss call and the independently reconstructed commit masks. The rank-1 fault preserved row count and denominator, so the decisive signal was the repeated ID at the loss.

```sh
rl-runcheck diagnose --format text --exit-policy ci resume-update examples/a800-resume-update/dp2-grpo.json
rl-runcheck diagnose --format text --exit-policy ci resume-update examples/a800-resume-update/dp2-ppo.json
rl-runcheck diagnose --format text --exit-policy ci resume-update examples/a800-resume-update/dp2-grpo-duplicate.json
```

The two healthy commands exit `0`. The injected case exits `10` and points to actor rank 1 at `worker_loss`. Installed-wheel controls also replace one global denominator with its local value and remove the PPO critic observation from one rank. The latter exits `20` for missing evidence. These receipts establish one synchronous optimizer update on the tested topology.

## Asynchronous recovery

The [synthetic receipt](async-synthetic.json) demonstrates how to audit recovery of two prompts and four trajectories on one data-parallel rank. Run it from the repository root after installing the wheel.

```sh
rl-runcheck diagnose --format text --exit-policy ci resume-update examples/a800-resume-update/async-synthetic.json
```

A `resume-update-async/v1` receipt describes the first resumed update and its planned recovery cohort. Each optional evidence section has its own run, checkpoint, update and target DP rank. Populate `rollout_admission` from successful worker admission events, `trajectory_write` from successful trajectory writes, and `worker_loss` from the rows that reached the actual loss call. Use a unique run ID for each resumed attempt, even for two attempts from the same checkpoint. Each row has a distinct source event ID. An extra write to the same trajectory ID is visible even when the recovered update trains on that trajectory only once.

Declare the expected prompt and trajectory IDs independently of the events being checked. The target rank identifies the trainer that consumes this cohort. It does not identify a rollout worker. Each planned trajectory must reach the captured loss once, and the token counts from its masks must sum to the denominator observed at the worker. Leave a section absent when observations cannot be linked to the planned IDs. The receipt covers no later updates, fresh samples, reward provenance or optimizer parameter state. Existing synchronous recovery schemas continue to cover their own evidence.

Use CI exit policy to distinguish verified evidence (0), a failed check (10), incomplete evidence (20), and an invalid receipt (2). The JSON result preserves all three outcomes when one stage fails.

## Late rollout replies across updates

RunCheck can replay a saved late-recovery receipt with the same command.

```sh
rl-runcheck diagnose --format text --exit-policy ci resume-update examples/a800-resume-update/late-synthetic.json
```

The synthetic example returns 10 at the queue boundary. Two retired IDs reenter the queue, one response-and-mask digest changes between writes, and the next worker loss uses both IDs again. The loss still normalizes over 64 active tokens, so its denominator check passes independently.

The `resume-update-late/v1` receipt covers one recovery attempt, one target data-parallel rank, and the first two adjacent optimizer updates after restore. Identify trajectories with stable logical IDs. Export `prior_loss` and `worker_loss` from actual worker rows, including each row's active token count and response-and-mask digest. Record the actual worker denominator. Each section identifies the same attempt, checkpoint and rank, and names its observed update. The prior loss supplies the retired cohort. The auditor checks the next loss against that cohort rather than trusting scheduler membership.

Record the delivery decision and its source update in `late_delivery`. Capture a queue digest map before delivery and an ordered snapshot after each applied write wave in `queue.after`. Set `wave` to 1 for the first write. Each snapshot contains its own source and destination update, plus a `present` map of observed ID-to-digest pairs. Use one observed boundary snapshot at wave 0 for a no-write control. An empty map represents a real readback that found no tracked entries. A missing wave stays visible as an evidence gap. The auditor matches a repeated loss row's digest to the final queue readback when both are available.

## Pause failure and owned request abort

A blocked rollout can still be computing an old request. The A800 control used one colocated, non-PD Ray request on vLLM 0.33. The active abort replay checks the internal request identity, the scheduler's terminal record, the generation count and the first update after explicit recovery. Use the synthetic fixtures to try the diagnostic offline.

```bash
rl-runcheck diagnose --format text --exit-policy ci resume-update examples/a800-resume-update/abort-synthetic.json
rl-runcheck diagnose --format text --exit-policy ci resume-update examples/a800-resume-update/abort-timeout-synthetic.json
rl-runcheck diagnose --format text --exit-policy ci resume-update examples/a800-resume-update/pause-canceled-synthetic.json
```

| Receipt | What it shows | CI exit |
|---|---|---:|
| [Scheduler confirmed](abort-synthetic.json) | The submitted internal ID reaches `FINISHED_ABORTED` before retry. Admission stayed closed and the first recovered update completed. | 0 |
| [Cleanup timed out](abort-timeout-synthetic.json) | The CPU control observed closed admission and a timeout at abort submission. | 10 |
| [Pause canceled](pause-canceled-synthetic.json) | The CPU control observed closed admission and cancellation at pause. | 10 |

Use `resume-update-abort/v1` with a run identifier and an independently declared `plan` containing the checkpoint identity and step, target rank, internal request SHA-256, token cap, and evidence kind. Each observed section repeats the run, checkpoint, rank and resumed update. Set the kind to `native`, `cpu_control`, or `synthetic` according to how you collected the evidence.

- Record the pause outcome and the observed admission guard. A native guard records new engine entries, old tokens delivered, engine resume entries and optimizer or publication entries before retry.
- Bind a submitted abort to the internal request digest. Capture the scheduler's status, active state, old tokens before pause, produced tokens and order relative to the retry. Abort submission alone yields exit 20 when the scheduler observation is missing.
- Record the verified optimizer update, publication, first request step, generated tokens, logprobs and actual worker loss rows and tokens after recovery. CPU controls carry no scheduler or recovery observation.
