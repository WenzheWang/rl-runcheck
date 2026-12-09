# Quickstart

Start with [RL RunCheck v0.2.0rc2](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc2). This tutorial installs the wheel, replays a recorded BF16 fault and repair, and shows how to inspect your own saved rollout update. Use Python 3.10 or later. [Release history](releases.md) lists which CLI each preview provides.

## Run an installed wheel

Download the RC2 wheel, source archive, and `SHA256SUMS` from the same release into an empty directory.

### Linux or macOS

```sh
shasum -a 256 -c SHA256SUMS
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --no-deps ./rl_fault_proxy-0.2.0rc2-py3-none-any.whl
.venv/bin/rl-runcheck diagnose capture --help
```

### Windows PowerShell

```powershell
Get-Content SHA256SUMS | ForEach-Object {
    $expected, $name = $_ -split '\s+', 2
    $actual = (Get-FileHash -LiteralPath $name -Algorithm SHA256).Hash
    if ($actual -ine $expected) { throw "SHA-256 mismatch for $name" }
}
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --no-deps .\rl_fault_proxy-0.2.0rc2-py3-none-any.whl
.\.venv\Scripts\rl-runcheck.exe diagnose capture --help
```

## Replay the BF16 fault and repair

Extract the source archive. In a POSIX shell, run:

```sh
tar -xzf rl_fault_proxy-0.2.0rc2.tar.gz
.venv/bin/python -I rl_fault_proxy-0.2.0rc2/examples/bf16-rollout-reload/check.py \
  rl_fault_proxy-0.2.0rc2/examples/bf16-rollout-reload/public-receipt.json
```

In PowerShell, use the same `tar -xzf` command and run:

```powershell
.\.venv\Scripts\python.exe -I .\rl_fault_proxy-0.2.0rc2\examples\bf16-rollout-reload\check.py .\rl_fault_proxy-0.2.0rc2\examples\bf16-rollout-reload\public-receipt.json
```

Read the `states` field. It returns `aligned_weight`, `stale_publication`, and `aligned_weight` for the healthy, fault, and repaired branches. The publication check compares the intended parameter and actual payload. Worker readback and fixed-token logprobs confirm the fault reached inference and the repair restored the healthy result. [Device case and interpretation](../examples/bf16-rollout-reload/README.md)

## Check your own run

Point the CLI at an attempt directory with one `update-capture/` child, or at the capture directory itself. Use the installed executable from your virtual environment.

```sh
.venv/bin/rl-runcheck diagnose --format text capture ./run-output
.venv/bin/rl-runcheck diagnose --format text capture ./run-output --step 20
```

On Windows use `.\.venv\Scripts\rl-runcheck.exe` for the same arguments. The first command selects an update only if one is present. The second requests step 20. The report names the job, step, and next check. Exit 0 means a report was produced. Read `check_status` for the verdict, including a fault or missing evidence. Input and selection errors exit with status 2. Omit `--format text` for JSON. [Directory and receipt contract](launcher-update-capture.md#diagnose-a-saved-directory)

## Try the synthetic replays

Both wheel demos return `synthetic_packet_consistent`. The critic example shows how to check the requested and effective attention backend. The small-to-large example checks a paired proxy experiment.

```sh
.venv/bin/rl-runcheck replay-example critic-backend
.venv/bin/rl-runcheck replay-example small-to-large
```

## Replay the editable LoRA trace from the source distribution

With the RC2 wheel installed and matching source archive unpacked, run:

```sh
.venv/bin/python -m rl_fault_proxy.diagnostic_evidence diffusion-step \
  rl_fault_proxy-0.2.0rc2/examples/diffusion-lora-reload
```

The synthetic trace returns `check_status: worker_observed` and `last_verified_stage: rollout_consumption`. [Fixture and edit examples](../examples/diffusion-lora-reload/README.md)

## Run from a source checkout

From the checkout root, add `src` to `PYTHONPATH` and run the corresponding module command.

```sh
export PYTHONPATH="$PWD/src"
python3 -m rl_fault_proxy diagnose --help
python3 -I examples/bf16-rollout-reload/check.py examples/bf16-rollout-reload/public-receipt.json
```

See the [case index](cases.md) for evidence types and the [workflow examples](workflows.md) for other tasks.
