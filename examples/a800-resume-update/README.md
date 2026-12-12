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

The replay compares observed input and optimizer evidence from the first update. The uninterrupted historical step is a cohort-level control. The raw checkpoint, tensor values, sample IDs and device logs stay at their source. The two public fixtures do not carry evidence for exact continuation of sampling RNG, independent reward correctness, multi-rank reductions, or async queue restoration.
