# Quickstart

Use RL RunCheck to inspect saved training and rollout evidence, identify the last verified stage, and account for accelerator allocations across attempts. The offline CLI requires Python 3.10 or newer.

## Choose a diagnosis to reproduce

| Question | Case | Evidence |
| --- | --- | --- |
| Did the sender publish an older parameter? | [BF16 stale publication](../examples/bf16-rollout-reload/README.md) | Captured on one A800 with a controlled fault and repair. The `0.2.0rc1` source distribution includes a CPU replay. |
| Can a worker acknowledge a bucket and leave its weights unchanged? | [AutoRLBench two-bucket case](../examples/autorlbench-bucket-sync/README.md) | Upstream receiver defect reproduced through CUDA IPC using synthetic BF16 tensors. Run from a checkout or a source distribution containing the case. |
| Which operation caused the score mismatch? | [Fixed-token ablation](../examples/qwen3-fixed-token-ablation/README.md) | A800 worker readback and two controlled interventions on the same token positions. |

Use the release assets together with the checksum list for the same tag. The commands on this page were written for a POSIX shell. Evidence from a CPU replay establishes the outcome for the saved receipt. Native collection has separate hardware and runtime requirements.

## Run an installed wheel

Download one `rl_fault_proxy-*-py3-none-any.whl` asset into an empty directory. From that directory, run the following in a POSIX shell. Installation and both replays work offline once you have the wheel. [GitHub Releases](https://github.com/WenzheWang/rl-runcheck/releases)

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --no-deps ./rl_fault_proxy-*-py3-none-any.whl
.venv/bin/rl-fault-proxy replay-example critic-backend
.venv/bin/rl-fault-proxy replay-example small-to-large
```

Both commands print JSON with `status` set to `synthetic_packet_consistent`.

| Example | What to inspect |
| --- | --- |
| `critic-backend` | `preflight` shows the requested and effective critic backend. `ppo_steps` records the simulated value forward and updates. `ppo_branch_allocated_gpu_seconds` is 30. |
| `small-to-large` | The 24-layer and 8-layer models each have a healthy and an injected-fault attempt. `gpu_seconds_for_four_trial_allocation` is 60. The example's constant reward leaves task and reward discrimination for a follow-up check. |

The timing, allocation, and model observations come from synthetic packets. Use `--receipt PATH` with a replay command to supply your own compatible archived summary. [Input and acceptance guide](replay-acceptance.md)

## Replay the editable LoRA trace from the source distribution

This example needs a wheel and matching source archive that include `diffusion-step`, introduced in `0.2.0rc1`. For the public `0.1.0` preview, use the two bundled replays above. To try the LoRA fixture from `main` today, [run from a source checkout](#run-from-a-source-checkout). With the matching `0.2.0rc1` assets, install the wheel as above and run:

```sh
tar -xzf rl_fault_proxy-0.2.0rc1.tar.gz
.venv/bin/python -m rl_fault_proxy.diagnostic_evidence diffusion-step \
  rl_fault_proxy-0.2.0rc1/examples/diffusion-lora-reload
```

Expect `check_status` to be `worker_observed` and `last_verified_stage` to be `rollout_consumption`. The trace contains invented records and placeholder digests. Edit a record to explore how the first failed check changes. [Fixture and edit examples](../examples/diffusion-lora-reload/README.md)

## Run from a source checkout

With Python 3.10 or later, run these commands from the repository root. The third command requires a checkout that includes the LoRA trace fixture. These examples use the standard library and can run without installing the package.

```sh
export PYTHONPATH="$PWD/src"
python3 -m rl_fault_proxy replay-example critic-backend
python3 -m rl_fault_proxy replay-example small-to-large
python3 -m rl_fault_proxy.diagnostic_evidence diffusion-step examples/diffusion-lora-reload
```

## Check your own run

Wheels built from the current checkout expose both `rl-runcheck` and `rl-fault-proxy`. Use the `diagnose` subcommand with an explicit evidence type. A launcher directory and a specific job and step are sufficient when the launcher produced RunCheck's capture layout.

```sh
rl-runcheck diagnose --format text launcher ./update-capture --job-id 12345 --step 20
```

Use the next check in the result to locate a missing receipt or inspect a measured discrepancy. The default output is JSON. For archived commands, including the module entry point, see [compatibility and evidence](compatibility.md).

- Recompute GRPO or PPO updates and reconcile Slurm parent allocations. [Import a verl run](replay-acceptance.md#recompute-observed-rl-updates)
- Locate the last verified stage in launch, worker, or diffusion evidence. [Pick a command for your receipt](compatibility.md)
- Measure time to the first correct localization and accelerator cost across attempts. [Score an independent comparison](replay-acceptance.md#time-an-independent-comparison)
- Report a reproducible case with its expected first difference and exact versions. [Contribute a case](../CONTRIBUTING.md)

Target-device validation stays with the experiment owner. For the review and execution handoffs, see the [workflow diagram](rl-run-overview.svg).
