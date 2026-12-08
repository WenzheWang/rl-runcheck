# RL RunCheck release notes

## 0.2.0rc1 local candidate

- Replay diffusion LoRA worker receipts through the existing diagnostic CLI, including v1 hash-only receipts and transaction-bound v2 observations.
- Select an evaluated forward probe with a separate operator approval tied to one reviewed round. Withdrawing that approval restores the stock probe when its receipt is admissible.
- Replay a FlowGRPO step-1 LoRA B publication, linking a prior optimizer sample to CUDA IPC, adapter installation and a later captured rollout using reported digests.
- Replay an editable synthetic trace from the source distribution without a GPU. No archived training traces or model weights are bundled.

## 0.1.0 public preview

This release is for engineers diagnosing RL runs with verl. On CPU, it recomputes lifecycle receipts, checks training and rollout observations from the same trajectory, totals accelerator-hours for Slurm parent jobs, and compares troubleshooting workflows using frozen cases and time to first answer.

## Getting started

- Install from the wheel and replay the two offline cases from an empty directory. The cases cover PPO startup failure and small-to-large validation. [Installation and expected output](docs/replay-acceptance.md#install-and-verify-the-preview).
- Recompute GRPO or PPO runs where the original events and Slurm accounting records are available. The tool reports reconciled updates, trajectories, tokens, and allocations. [Lifecycle input contract](docs/replay-acceptance.md#recompute-observed-rl-updates).
- When contributing a case, include the smallest reproducible input, the expected first point of divergence, and accounting records for failures and retries. [Contribution guide](CONTRIBUTING.md).

## Supported scope

| Scenario | Public preview coverage |
|---|---|
| Offline installation and replay | The CPU core uses only the Python standard library. The packaged examples use synthetic data. The Linux CI matrix covers Python 3.10 and 3.12. |
| Import from actual training | Supports caller-supplied single-node verl observer v1 receipts that follow the documented contract. |
| Forward diagnostics | Pass `--profile PATH` with an independently pinned local admission profile for `rsi-forward`, `forward_loop`, and `diagnostic_evidence worker`. A missing profile yields an unsupported result. |
| Fault scoring | Uses frozen ground truth and timestamped submissions to score localization and incorrect judgments and recompute parent-job costs. Quantifying time savings and reduced retry accelerator-hours for online strategies requires new comparisons on actual hardware. |
| Framework and device extensions | Native low precision, cross-backend extensions, and promotion of distributed strategies each require acceptance evidence from the matching hardware and software versions, with original receipts. |

The source code and project-generated synthetic examples use [Apache-2.0](LICENSE). The bundled replay cases use synthetic evidence.

See the receipt scopes and validation requirements for each entry point. [Compatibility](docs/compatibility.md).
