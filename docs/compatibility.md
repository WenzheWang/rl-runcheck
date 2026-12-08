# Compatibility and evidence

Use the entry point that matches your evidence. Each row describes the input and observation scope of the preview.

| Task | Entry point | Evidence and scope |
|---|---|---|
| Offline installation and replay | `replay-example` | Ubuntu 24.04, CPython 3.10 and 3.12. Both bundled examples are synthetic and can be rerun without device libraries. |
| Recompute completed RL updates | `replay-verl-lifecycle` | Reads caller-supplied single-node verl observer v1 receipts for GRPO and PPO. Recomputes observed updates, consumed trajectories, exit status, and allocations. Restoring a saved checkpoint is a separate check. |
| Inspect weight sync and find a forward difference | `rsi-forward RECEIPT --profile PATH --state-dir DIR`, `python -m rl_fault_proxy.diagnostic_evidence worker RECEIPT --profile PATH` | Checks saved CUDA IPC worker readback and fixed-token logprobs for the supported software MXFP8-to-BF16 receipt format. A caller-supplied [admission profile](architecture.md#how-diagnostic-policies-carry-forward) pins the runtime, checkpoint, and probes. |
| Inspect a diffusion adapter reload | `python -m rl_fault_proxy.diagnostic_evidence diffusion RECEIPT` | Checks one BF16 LoRA-A slice through CUDA IPC and the active GPU buffer for the [dense, unmerged TP=1 receipt](diffusion-lora-readback.md). The result covers the sampled bytes only. |
| Replay a FlowGRPO LoRA B publication | `python -m rl_fault_proxy.diagnostic_evidence diffusion-step RUN_DIR` | Compares the sampled optimizer output, CUDA IPC payload, adapter identity and the active digest from a later captured request. See [trace scope and requirements](diffusion-lora-readback.md#replay-a-first-flowgrpo-lora-b-step). |
| Check a reduced model and placement | `run-study`, `plan-layout` | Study records tie a probe to model identity and trigger conditions. The planner estimates placement costs. Late instability, expert routing, and distributed communication require the matching target conditions. |
| Compare diagnosis and report cost | `score-diagnosis`, `allocation-cost` | Paired diagnosis records and Slurm parent allocations. Archive replays can measure reading time. Prospective real-fault tests are needed to measure savings in device retries. |
| Validate additional runtimes and precision | `python -m rl_fault_proxy.migration capture` and `diff`, `check-operator` | Static version comparison and CPU evidence checks can inform admission. Full slime/SGLang integration, native Ascend MXFP8/MXFP4, asynchronous rollout and MoonEP require validation on the actual runtime and hardware. |

The CLI and versioned evidence fields are the supported integration surfaces for preview users. The [diagnostic module diagram](rsi-module-architecture.svg) shows which components read receipts and which select a text forward probe. Record the exact source revision, effective config and fixture hashes when reporting a result. See the [acceptance guide](replay-acceptance.md) for input formats and [release notes](../CHANGELOG.md) for scope changes.
