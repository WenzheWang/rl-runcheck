# Gradient capture patch for upstream verl FSDP

The patch targets a pinned upstream version, [verl commit bfff4d90b911f412a0856abecffc15eeafb78977](https://github.com/verl-project/verl/commit/bfff4d90b911f412a0856abecffc15eeafb78977), checked on 2026-10-23. Future versions of main require their own compatibility checks.

`prepare-verl-patch` generates a diff file. It checks that the full SHA256 of `verl/workers/engine/fsdp/transformer_impl.py` is `717b595c729469bde375234710b967e5b4a8d39ba93419f7b2a380f080483842`. It rejects a different file, existing local edits, or duplicate instrumentation. The check covers this source file alone. Source changes, training execution, and validation of the checkout and runtime dependencies are separate steps.

```bash
PYTHONPATH=src python -m rl_fault_proxy prepare-verl-patch /path/to/verl --out artifacts/verl-capture-patch
```

Review capture.patch and patch-receipt.json, run `git apply --check /absolute/path/to/capture.patch` in the designated checkout, and apply the patch through that environment's code management process. Each worker's Python environment must be able to import this repository.

## Capture stage and scope

Instrumentation runs in FSDPEngine.optimizer_step after GradScaler.unscale_ and before clip_grad_norm_. It observes gradients for parameters with requires_grad in that engine, explicitly converting each DTensor to a local shard to avoid an implicit global reduction. None stays missing. Frozen parameters are outside the expected set. Inactive experts can legitimately have no gradient, so interpret the missing count against the expected active set.

Set RL_FAULT_PROXY_CAPTURE_DIR to a precreated results directory and specify RL_FAULT_PROXY_RUN_ID. The patch imports the collector only when a capture directory is configured. Capture errors propagate to the caller. Treat missing observations as missing evidence.

Each engine exclusively creates a new JSONL file bound to its creating PID and thread, rank, run_id, and output directory. It records verl-gradient/v1, the reference source version, the local call sequence, the unscaled_pre_clip stage, and the four tensor counts. The capture uses its own schema, and the local call sequence counts invocations. Multiple engines or processes must each use their own file. Use a new output directory and run identity when resuming training.

Sharding, replication, and shared parameters prevent a simple sum of rank-local counts from representing the full model. The collector covers gradients only. Obtain optimizer state, applied, policy version, and the synchronization ACK separately. GradScaler.step can skip an update internally even if the method returns normally.

A reduction norm can overflow even when every element is finite. Norm overflow and numerical update errors require measurements at their respective stages.

## Method-level compatibility check

```bash
PYTHONPATH=src python scripts/validate_verl_optimizer.py --source-root /path/to/verl --device cpu --out artifacts/verl-method-cpu
PYTHONPATH=src python scripts/validate_verl_optimizer.py --source-root /path/to/verl --device cuda --out artifacts/verl-method-cuda
```

The validator checks the source fingerprint, then extracts and executes optimizer_step from the upstream source. It uses PyTorch Linear, SGD, and GradScaler to test healthy and nonfinite gradient paths and compares healthy updates before and after instrumentation. Only the fingerprinted method executes. The full verl dependencies, Ray, FSDP sharding, collectives, and LLM training are outside this check.

Track patch applicability, execution of the isolated method, the full FSDP engine, the full verl RL loop, and long-horizon A5 validation as separate checks. The patch targets the specified FSDP engine method. Megatron, VeOmni, FSDP Turbo, and implementations that override optimizer_step require their own analysis.

For full framework integration, identify the PyTorch, inference engine, and extension versions. Confirm the capture point in real workers and collect receipts from actual updates and rollout receivers.
