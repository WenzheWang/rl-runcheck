# Accept an RL-Kernel change using run evidence

Check what the workers executed, compare selected-token logprobs, and measure the complete RL update. A numerical pass supports a parity claim. A speed claim also requires matched runtime versions and workload, task-quality checks, and an end-to-end timing comparison.

## Verify worker dispatch and fallback

Keep the original `readbacks/*.json` from the upstream run. Use the [RL-Kernel VIME runbook](https://rl-align.github.io/RL-Kernel/usage/qwen3-vime-consistency/) and retain the [upstream validator](https://github.com/RL-Align/RL-Kernel/blob/ea0528a8762eeac6341f072401c0681bbc605f3e/rl_engine/integrations/orchestrators/vime/experiments/dense/validate_run.py) result alongside the files. Inventory the workers from the launcher before inspecting the outcome.

From the source checkout or an installed wheel:

```sh
rl-fault-proxy check-rl-kernel-dispatch run-readbacks.json /path/to/run/readbacks
```

The manifest uses `schema_version: 1`, the upstream `source_commit` (40-character lower-case Git SHA), the run's `run_id`, and a `workers` object keyed by JSON basename. Each worker specifies its file `sha256`, `framework` (`megatron` for training or `vllm` for rollout), and an `operators` map such as `{"attention":"R/R","ffn":"R/R","logp":"R/R"}`. Declare only the modules the worker is expected to execute. Use one manifest per run.

For each listed module, the checker requires an installed hook, a positive worker-reported call count, the declared R/R case, an RL-Kernel implementation and backend ID, explicit operator-level `fallback: false`, and an empty worker fallback list. It returns `rejected` on reported fallback or incorrect dispatch and `unverified` when evidence is missing. Both return exit 1. A schema or input error returns exit 2. The verdict applies to the workers and operators in the manifest. A worker file without a run ID can support the separate `reported_dispatch_status`, while the run-level verdict stays `unverified`. Native P/P routes use the upstream validator, including the Megatron native logp marker.

## Stop CI on a numerical failure

Use the matched operator check before measuring a complete RL update.

```sh
rl-fault-proxy check-operator operator-spec.json --exit-policy ci
```

For an actor operator, capture the logits, labels, mask and incoming loss gradient from the same real backward call when they apply. Include the incoming gradient in the frozen input descriptors. Record the effective input, output and incoming gradient dtypes and the autocast settings on the worker. Match those settings during replay and reproduce the captured stock output before interpreting the candidate gradient comparison. Record an unchanged implementation replay to measure repeatability, then change only the candidate operator. Compare the forward values and required input gradients for masked and boundary cases. Preserve the raw trace and tensor receipt beside the spec.

The CI policy exits 10 on a forward or backward tolerance failure and 2 on an invalid input or a missing required gradient. A numerical pass exits 0. The default report policy exits 0 for either valid numerical result. The JSON verdict reports the supplied values and comparisons. Use worker dispatch, checkpoint and rollout parity evidence separately before interpreting full-update performance.

## Recompute the upstream Qwen3-8B archives

Fetch the pinned public files from the RunCheck source root. The specs bind the original bytes to the revision. Python recomputes mismatch counts and timing from the step records without a GPU.

```sh
pin=ea0528a8762eeac6341f072401c0681bbc605f3e
base="https://raw.githubusercontent.com/RL-Align/RL-Kernel/$pin/reports/archive/experiments/dense"
archive=$(mktemp -d)
curl -fsSL "$base/convergence_s1234_g10_g11/rounds.csv" -o "$archive/h100-rounds.csv"
curl -fsSL "$base/convergence_s1234_g10_g11/runs.csv" -o "$archive/h100-runs.csv"
curl -fsSL "$base/pr396_rocm_s1234_g10_g11_200/rounds.csv" -o "$archive/mi300x-rounds.csv"
curl -fsSL "$base/pr396_rocm_s1234_g10_g11_200/validation-summary.json" -o "$archive/mi300x-validation.json"
rl-fault-proxy check-rl-kernel-archive examples/rl-kernel-h100.json "$archive/h100-rounds.csv" "$archive/h100-runs.csv"
rl-fault-proxy check-rl-kernel-archive examples/rl-kernel-mi300x.json "$archive/mi300x-rounds.csv" "$archive/mi300x-validation.json"
```

Each archive contains a 200-update native P/P arm and a strict RL-Kernel R/R arm.

| Evidence | P/P → R/R exact logprob mismatches | Full-update interpretation |
| --- | --- | --- |
| [8×H100 archive](https://github.com/RL-Align/RL-Kernel/tree/ea0528a8762eeac6341f072401c0681bbc605f3e/reports/archive/experiments/dense/convergence_s1234_g10_g11) | 5,764,529 / 9,927,045 → 0 / 9,806,995 active tokens | Component revisions differ between arms. Use the numeric replay and leave the speed comparison open. |
| [8×MI300X archive](https://github.com/RL-Align/RL-Kernel/tree/ea0528a8762eeac6341f072401c0681bbc605f3e/reports/archive/experiments/dense/pr396_rocm_s1234_g10_g11_200) | 8,662,719 / 10,912,549 → 0 / 9,400,614 active tokens | Mean update time was 84.52 → 99.21 s. The R/R arm took 17.4% longer per update and generated fewer tokens. Pooled response throughput after step 0 was 80.78 → 59.28 tokens/GPU/s. |

The archive reports expose upstream strict-validation summaries. The original per-worker readbacks are outside these public packets, so raw dispatch and fallback counts remain unknown in the replay. The MI300X throughput divides the sum of generated response tokens by the sum of post-warmup step seconds and eight GPUs. Different generated lengths and descriptive training rewards limit the comparison to this recorded run. For a promotion decision, follow the [full-window quality and performance gate](architecture.md).

RunCheck's [four-GPU CP2/TP2 canary](../examples/long-context-tail/README.md#physical-cp2tp2-validation) uses PyTorch and NCCL directly to check selected-token logprobs across distributed shards on A800.
