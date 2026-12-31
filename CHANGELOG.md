# RL RunCheck release notes

Use the [preview release history](docs/releases.md) to find the matching commit, CLI, and artifacts for each published version.

## 0.2.0rc5 (candidate)

- Replay a [native vLLM update through the first matching GRPO loss](examples/a800-native-update/README.md). Compare the expected scope with the recorded publication, worker state, request, trace and actual loss. The four portable cases distinguish a healthy update, an omitted application, missing worker evidence, and recovery after reapplication.

## [0.2.0rc4](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc4)

- Diagnose the first repeated image request after an offline vLLM checkpoint reload. The [A800 replay](examples/vllm-mm-reload/README.md) distinguishes a recorded encoder-cache miss from missing evidence and includes a healthy control.
- Preserve the verified per-rank GRPO loss evidence when the launcher exits before the first batch is sealed. Report missing termination evidence, truncated final records, and damaged intermediate records separately.
- Bind [macOS 26 ARM64 release verification](docs/releases.md#verify-a-candidate-before-publishing) to the build commit, original wheel SHA-256, and critical replay inputs. The hosted CI job and native local replay produce the same receipt format.
- Document the [four-A800 GRPO admission crossover](docs/launcher-update-capture.md#measure-live-admission-overhead), including full-step and weight-update timing under fixed-token replay.

## [0.2.0rc3](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc3)

- Diagnose an archived native GRPO job directory through publication, the first actual actor loss and Slurm parent accounting. Preserve observed per-rank loss when the first batch did not seal.
- Use the versioned offline installation and BF16 replay in the README. The source test command works when its subprocesses change directories. Optional Hugging Face trials give an environment hint when PyTorch or Transformers is missing.

- Replay the first GRPO or PPO update after restoring an A800 checkpoint. The diagnostic checks sample consumption, worker loss inputs and token denominators, and sampled optimizer state.
- Replay two consecutive native Kimi K3 TP2 IPC updates against independent cold loads, with KDA readback on both Ascend ranks and policy-version spans and logprobs from the first requests.
- Use `diagnose derived-state` to separate a source-weight mismatch from stale packed weights or a fixed-input output mismatch. The Kimi K3 KDA case includes stale and repaired Ascend component receipts.
- Replay five captured cases from an Ascend 950DT BF16 TP2 canary. The recorded faults distinguish a stale sent shard, an omitted worker load, and a stale native request version with correct active weights.
- Audit a saved launcher attempt as one report, including its replay references, captured rollout updates, and the Slurm parent allocation even when the launcher failed before writing a capture.
- Diagnose each arm of the recorded BF16 publication case with `rl-runcheck diagnose bf16-reload`, using the same report and next-action fields as other evidence inputs.
- Use `diagnose --exit-policy ci` to distinguish a blocked check from an incomplete observation while preserving the report-only default.
- Install one checksum-verified candidate wheel offline on Linux, macOS, and Windows, and replay the BF16 case and missing-payload control on all three platforms.

## [0.2.0rc2](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc2)

- Diagnose a saved launcher output directory without constructing a separate specification. When more than one update is present, select the intended step explicitly. Partial reports list the missing receipts.
- Use the `rl-runcheck diagnose` command to read the same versioned diagnosis as JSON or text. Inspect each declared vLLM rank, including missing ranks, for a single synchronized update.
- Verify the installed wheel and the existing A800 BF16 publication replay on Linux, Intel macOS, and Windows. Device collection has its own runtime requirements.

## [0.2.0rc1](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc1)

- Validate a predeclared wall-time and accelerator-seconds budget for each arm of a diagnosis comparison. Protocol v2 reports known breaches and incomplete accounting while preserving v1 replay.

- Audit pinned RL-Kernel worker reports for recorded dispatch and fallback. Replay the 200-update Qwen3-8B H100 and MI300X archives to recompute exact-logprob mismatches and descriptive timing.
- Reproduce a BF16 Qwen2.5-0.5B-Instruct long-context forward with physical CP2/TP2 on four A800 GPUs. Compare every response token with an unsharded reference and run a tail-error control.

- Replay diffusion LoRA worker receipts through the existing diagnostic CLI, including v1 hash-only receipts and transaction-bound v2 observations.
- Select an evaluated forward probe with a separate operator approval tied to one reviewed round. Withdrawing that approval restores the stock probe when its receipt is admissible.
- Choose an experimental first probe before collection from settled history for the exact runtime, checkpoint and transport. Report the stock control alongside the inherited choice.
- Audit selected BF16 parameter digests from actor intent through vLLM worker activation and the observed policy versions of the first completed requests. A synthetic sample can be replayed from an isolated wheel installation.
- Replay paired CPU cases for a missing zero-count expert-rank dispatch receipt and a late logprob outlier after logical CP/TP reconstruction. The source distribution checks both pairs with no accelerator dependencies.
- Replay a FlowGRPO step-1 LoRA B publication, linking a prior optimizer sample to CUDA IPC, adapter installation and a later captured rollout using reported digests.
- Replay an editable synthetic trace from the source distribution without a GPU. No archived training traces or model weights are bundled.
- Replay the recorded A800 BF16 stale-publication experiment from the source distribution, including healthy and repaired controls.

## [0.1.0 public preview](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.1.0)

This release is for engineers diagnosing RL runs with verl. On CPU, it recomputes lifecycle receipts, checks training and rollout observations from the same trajectory, totals accelerator-hours for Slurm parent jobs, and compares troubleshooting workflows using frozen cases and time to first answer.

### Getting started with 0.1.0

- Install from the wheel and replay the two offline cases from an empty directory. The cases cover PPO startup failure and small-to-large validation. [Installation and expected output](docs/replay-acceptance.md#install-and-verify-the-preview).
- Recompute GRPO or PPO runs where the original events and Slurm accounting records are available. The tool reports reconciled updates, trajectories, tokens, and allocations. [Lifecycle input contract](docs/replay-acceptance.md#recompute-observed-rl-updates).
- When contributing a case, include the smallest reproducible input, the expected first point of divergence, and accounting records for failures and retries. [Contribution guide](CONTRIBUTING.md).

### Scope of 0.1.0

| Scenario | Public preview coverage |
|---|---|
| Offline installation and replay | The CPU core uses the Python standard library. The two 0.1.0 wheel demos use synthetic data. The Linux CI matrix covers Python 3.10 and 3.12. |
| Import from actual training | Supports caller-supplied single-node verl observer v1 receipts that follow the documented contract. |
| Forward diagnostics | Pass `--profile PATH` with an independently pinned local admission profile for `rsi-forward`, `forward_loop`, and `diagnostic_evidence worker`. A missing profile yields an unsupported result. |
| Fault scoring | Uses frozen ground truth and timestamped submissions to score localization and incorrect judgments and recompute parent-job costs. Quantifying time savings and reduced retry accelerator-hours for online strategies requires new comparisons on actual hardware. |
| Framework and device extensions | Native low precision, cross-backend extensions, and promotion of distributed strategies each require acceptance evidence from the matching hardware and software versions, with original receipts. |

The source code and project-generated synthetic examples use [Apache-2.0](LICENSE). Later versions also ship the recorded BF16 case in the source archive.

See the receipt scopes and validation requirements for each entry point. [Compatibility](docs/compatibility.md).
