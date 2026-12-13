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
