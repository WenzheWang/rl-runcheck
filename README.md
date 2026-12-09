# RL RunCheck

Diagnose RL training and rollout failures from saved evidence. RL RunCheck helps engineers identify the last verified stage, choose the next check, and count accelerator time across retries.

## Replay a stale BF16 publication

An A800 worker acknowledged a transfer and served requests with the previous policy's weights in a controlled three-way experiment. The captured receipt compares the actor's intended parameter, the bytes actually sent, and the live worker readback. The first difference is at publication. The same fixed response scores recover after the correct weight is republished. [Case and collection method](examples/bf16-rollout-reload/README.md)

Download the `rl_fault_proxy-0.2.0rc1.tar.gz` source distribution and `SHA256SUMS` from the [v0.2.0rc1 release](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc1). Verify the archive digest and use Python 3.10 or later to replay the captured result offline.

```sh
tar -xzf rl_fault_proxy-0.2.0rc1.tar.gz
cd rl_fault_proxy-0.2.0rc1/examples/bf16-rollout-reload
python3 check.py public-receipt.json
```

The healthy, injected-fault and repaired observations report `aligned_weight`, `stale_publication` and `aligned_weight` respectively.

## Verify an offline wheel installation

Download the `rl_fault_proxy-*-py3-none-any.whl` asset into an empty directory. With Python 3.10 or later, install the wheel and run both cases offline. [GitHub Releases](https://github.com/WenzheWang/rl-runcheck/releases)

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --no-deps ./rl_fault_proxy-*-py3-none-any.whl
.venv/bin/rl-fault-proxy replay-example critic-backend
.venv/bin/rl-fault-proxy replay-example small-to-large
```

Both cases return `synthetic_packet_consistent`. The first shows a PPO critic loader overriding SDPA with FlashAttention 2. The second compares a 24-layer model and an 8-layer proxy across healthy and injected-fault attempts. The replays use synthetic evidence and require no model weights or accelerator. [Expected output, source checkout, and editable fixture](docs/quickstart.md)

## Choose a workflow

| If you want to… | Start here |
| --- | --- |
| Recompute observed GRPO or PPO updates and Slurm allocation cost | [Import a verl run](docs/replay-acceptance.md#recompute-observed-rl-updates) |
| Trace a startup failure or compare train and rollout logprobs | [Inspect launch and worker receipts](#use-a-single-receipt-to-decide-what-to-check-first) |
| Trace a diffusion LoRA reload or FlowGRPO publication | [Check diffusion LoRA evidence](docs/diffusion-lora-readback.md) |
| Trace a BF16 vLLM update through the first rollout requests | [Audit native Weight Checker evidence](docs/architecture.md#audit-a-vllm-weight-update) |
| Check an empty expert rank or run a four-GPU long-context logprob comparison | [Run the paired development probes](#run-paired-development-probes) |
| Verify RL-Kernel dispatch, fallback and update measurements | [Audit worker receipts and replay pinned 200-update archives](docs/rl-kernel-acceptance.md) |
| Diagnose acknowledged CUDA IPC weights that never loaded | [Replay the AutoRLBench two-bucket case](examples/autorlbench-bucket-sync/README.md) |
| Compare troubleshooting strategies on independent cases | [Score localization time and cost](docs/replay-acceptance.md#time-an-independent-comparison) |
| Share a reproducible case | [Contribute a case](CONTRIBUTING.md) |

![RL RunCheck workflow from external run evidence through offline import, diagnosis and measurement to evaluator and owner review](docs/rl-run-overview.svg)

The CPU tools replay supported receipts and report evidence gaps. Frameworks and schedulers run the workloads. Independent evaluators control held-out cases. Experiment owners authorize target retests and strategy changes. Support depends on the receipt, runtime, and precision path. [Compatibility](docs/compatibility.md) · [Release notes](CHANGELOG.md) · [End-to-end architecture](docs/rl-rsi-end-to-end.md)

### Run paired development probes

From a source checkout, run `python3 examples/empty-ep-rank/check.py --case pair` and `python3 examples/long-context-tail/check.py`. Each makes a healthy and one-fault synthetic receipt, then reports the outcome and fault location. The [empty EP rank case](examples/empty-ep-rank/README.md) omits only the zero-count dispatch row for one logical rank. The [long-context tail case](examples/long-context-tail/README.md) changes one rollout logprob at response index 4095 among 4096 valid positions; its CP2/TP2 mapping is logical. These are portable local regression cases, not evidence that native distributed execution or a target training run passed.

The [physical CP2/TP2 case](examples/long-context-tail/README.md#physical-cp2tp2-validation) also runs Qwen2.5-0.5B-Instruct with NCCL on four A800 GPUs and checks all 4,096 response logprobs against an unsharded reference.

## Use prior results to choose the next parity experiment

When weight and scale readback agrees but actor and rollout logprobs differ, hold the weights and trajectory fixed and compare two actor scoring methods. Use the stock scorer as the baseline. Evaluate a candidate that uses the same forward implementation as rollout to help locate the first discrepancy.

Run the following commands from the repository root. Set `stock` to the original worker receipt and `matched` to the candidate receipt from the same comparison. Retain `history` across trials. Set `profile` to the local admission profile that the data owner pinned independently of both receipts. The comparison and queries run on CPU. [Admission profile and comparison criteria](docs/architecture.md#how-diagnostic-policies-carry-forward).

```bash
export PYTHONPATH="$PWD/src"
stock=/path/to/stock-receipt.json
matched=/path/to/matched-receipt.json
profile=/path/to/admission-profile.json
history=artifacts/forward-history
python -m rl_fault_proxy rsi-forward "$stock" --profile "$profile" --state-dir "$history"
python -m rl_fault_proxy.forward_loop "$stock" --profile "$profile" --candidate "$matched" --state-dir "$history"
python -m rl_fault_proxy.forward_loop "$stock" --profile "$profile" --next-recipe --state-dir "$history"
```

The first command checks weights, scales, versions, and token-level readings to choose the next diagnostic step. The second compares the same checkpoint, update, and fixed response and records the decision. The third returns the diagnostic approach to prioritize for the next trajectory in the same environment. A missing profile yields an unsupported result. Establish fresh evidence when changing checkpoints, probes, or the runtime.

If collection has not started, run `python -m rl_fault_proxy rsi-forward "$preflight" --preflight --profile "$profile" --state-dir "$history"`. This read-only preflight consults exact-scope settled history to select an eligible matched or stock first probe. After collection, obtain fresh worker receipts and per-token scores before comparing or reusing a result. [Preflight evidence and fallback](docs/architecture.md#select-an-experimental-probe-before-collection)

For a policy reviewed outside the trial history, use `--reviewed-diagnostic --owner-decision /path/to/current-owner-decision.json` in place of `--next-recipe`. This reads the operator's current decision for an exact evaluated round. Without a matching approval it selects the stock probe when the receipt supports one. [Review and withdrawal contract](docs/architecture.md#reviewed-diagnostic-selection).

### Inspect a live rollout update

Use [offline inspection during training](docs/launcher-update-capture.md#inspect-a-capture-while-training-runs) to check existing update files on CPU. Use [launcher update capture](docs/launcher-update-capture.md) to join the actor export, actual IPC buffer, post-load worker, first scheduled requests, token trajectories and Slurm parent receipt.

### Localize and test a fixed-token mismatch

When active weights match and token scores still differ, [locate the first monitored layer difference](docs/layer-trace.md). The [A800 fixed-token case](examples/qwen3-fixed-token-ablation/README.md) uses native trace replay and quantifies the separate and combined effects of two BF16 interventions.

### Use a single receipt to decide what to check first

```bash
PYTHONPATH=src python -m rl_fault_proxy.diagnostic_evidence launch spec.json trace.json --job job.json
PYTHONPATH=src python -m rl_fault_proxy.diagnostic_evidence worker /path/to/stock-receipt.json --profile /path/to/admission-profile.json
PYTHONPATH=src python -m rl_fault_proxy.diagnostic_evidence diffusion /path/to/diffusion-lora-receipt.json
PYTHONPATH=src python -m rl_fault_proxy.diagnostic_evidence diffusion-step /path/to/flowgrpo-run
```

All four commands return the same fields. The launch check uses the `check-launch` spec and trace formats. The caller can generate an optional `job.json` from scheduler records. It includes a unique attempt `run_id`, the `config_sha256` matching the spec, the `trace_sha256` of the original trace file, and a lowercase `state` such as `cancelled`. If the scheduler state is omitted, `job_state` is `unknown`. The `worker` check requires a profile that matches the stock receipt. A missing profile yields an unsupported result.

Use `diffusion` to replay one unmerged BF16 LoRA-A slice from a TP=1 worker. It checks the actor's intended bytes, publisher payload, CUDA IPC receiver, active adapter ID, and actual worker readback in order. The input contract and collection points are described in [Diffusion LoRA readback](docs/diffusion-lora-readback.md).

Use `diffusion-step` to replay FlowGRPO step-1 publication from a directory containing `exit-code` and `trace/pid-*.jsonl`. It links the observed optimizer sample to the published BF16 rank-8 LoRA B bytes, checks CUDA IPC receipt and installation, and compares the active GPU projection from a later captured request. The association is based on the recorded process, order, tensor and digest. The [synthetic replay](examples/diffusion-lora-reload/README.md) ships with the source distribution and requires no training library. See the [trace guide](docs/diffusion-lora-readback.md#replay-a-first-flowgrpo-lora-b-step) for evidence limits.

Read `job_state` for job status, `last_verified_stage` for the last stage that passed, and `observed_boundary` to distinguish `missing_evidence` from `failed_check`. All four leave `root_cause: null` pending independent evidence of causality. If the canary passed and the parent job failed, start with the saved artifacts and final acceptance checks. If the first weight swap has no readings, check whether that stage started and finished. The commands are read-only and hash the input files. Run text forward strategy experiments with the `forward_loop` command above. [Modules and data flow](docs/rsi-module-architecture.svg).

## Explore more

- [Workflow and CLI examples](docs/workflows.md) covers source examples, imports, resilience simulation, component migration, and target retests.
- [Diagnostic and probe-selection architecture](docs/architecture.md) explains evidence ownership, exact-round approval, withdrawal, and fallback.
- [End-to-end RL workflow](docs/rl-rsi-end-to-end.md) places evidence collection, small-model validation, and low precision in the training loop.
- [Contributing](CONTRIBUTING.md) explains how to share a minimal replay and run validation. [Security reports](SECURITY.md) describes how to report sensitive issues privately.
