# Quickstart

RL RunCheck checks RL training and rollout evidence. It can replay a failure, locate the earliest stage supported by the evidence, and account for accelerator allocations including retries. Python 3.10 or newer is required for the CPU tools. The examples below require no model, accelerator, or network access.

## Run an installed wheel

Copy the wheel you want to verify into an empty directory. Run:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --no-deps ./rl_fault_proxy-*-py3-none-any.whl
.venv/bin/python -m rl_fault_proxy replay-example critic-backend
.venv/bin/python -m rl_fault_proxy replay-example small-to-large
```

Both examples return `synthetic_packet_consistent`. The first models a PPO critic backend mismatch and accounts for 30 synthetic card-seconds. The second compares a reduced model with its source model and accounts for 60 synthetic card-seconds across four attempts. A successful replay confirms that the tool checked the sample packet and reproduced its accounting.

In a source checkout, run the same examples with `PYTHONPATH=src python3 -m rl_fault_proxy` in place of the installed interpreter and module invocation.

## Check your own run

Use the [evidence and CLI guide](replay-acceptance.md) for GRPO/PPO updates, case diagnosis, and Slurm accounting. Start with the [compatibility table](compatibility.md) to select an entry point for the evidence you have. A new runtime, precision, or layout needs its own device validation.

[Architecture](rl-run-overview.svg) · [Contributing](../CONTRIBUTING.md) · [Release notes](../CHANGELOG.md)
