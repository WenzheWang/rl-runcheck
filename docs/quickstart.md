# Quickstart

Start with the [published RunCheck v0.2.0rc5 preview](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc5) to replay a saved vLLM weight update through the first matching GRPO loss. Use Python 3.10 or later. The [release history](releases.md) maps each preview to its supported commands.

<a id="replay-a-native-update-with-the-rc5-candidate"></a>

## Replay a native update with RC5

Follow the [four-case CPU walkthrough](native-update-replay.md) to verify and install the published RC5 wheel, extract the matching source archive, and replay the four sanitized receipts. The walkthrough prints the expected CI exits and explains how a stale rank and a missing readback lead to different outcomes. [Release reproduction guide](https://github.com/WenzheWang/rl-runcheck/releases/download/v0.2.0rc5/REPRODUCTION.md)

## Original RC4 tutorial

The original tutorial below uses the [RC4 release](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc4) and its matching source archive and checksums. Start in a separate directory to keep each version's files together.

<a id="run-an-installed-wheel"></a>

## Run an installed wheel with RC4

Download the RC4 wheel, source archive, and `SHA256SUMS` from the release page into an empty directory.

### Linux or macOS

```sh
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --no-deps ./rl_fault_proxy-0.2.0rc4-py3-none-any.whl
.venv/bin/rl-runcheck diagnose capture --help
```

### Windows PowerShell

```powershell
Get-Content SHA256SUMS | ForEach-Object {
    $expected, $name = $_ -split '\s+', 2
    $actual = (Get-FileHash -LiteralPath $name -Algorithm SHA256).Hash
    if ($actual -ine $expected) { throw "SHA-256 mismatch for $name" }
}
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --no-deps .\rl_fault_proxy-0.2.0rc4-py3-none-any.whl
.\.venv\Scripts\rl-runcheck.exe diagnose capture --help
```

## Replay the BF16 fault and repair

Extract the source archive. In a POSIX shell, run:

```sh
tar -xzf rl_fault_proxy-0.2.0rc4.tar.gz
.venv/bin/python -I rl_fault_proxy-0.2.0rc4/examples/bf16-rollout-reload/check.py \
  rl_fault_proxy-0.2.0rc4/examples/bf16-rollout-reload/public-receipt.json
```

In PowerShell, use the same `tar -xzf` command and run:

```powershell
.\.venv\Scripts\python.exe -I .\rl_fault_proxy-0.2.0rc4\examples\bf16-rollout-reload\check.py .\rl_fault_proxy-0.2.0rc4\examples\bf16-rollout-reload\public-receipt.json
```

Read the `states` field. It returns `aligned_weight`, `stale_publication`, and `aligned_weight` for the healthy, fault, and repaired branches. The publication check compares the intended parameter and actual payload. Worker readback and fixed-token logprobs confirm the fault reached inference and the repair restored the healthy result. [Device case and interpretation](../examples/bf16-rollout-reload/README.md)

## Replay through the current CLI

Install the RC4 wheel, extract the matching source archive, and activate the virtual environment. Run the commands from the extracted archive directory.

```sh
rl-runcheck diagnose --exit-policy ci bf16-reload examples/bf16-rollout-reload/public-receipt.json --case healthy
rl-runcheck diagnose --exit-policy ci bf16-reload examples/bf16-rollout-reload/public-receipt.json --case fault
rl-runcheck diagnose --exit-policy ci bf16-reload examples/bf16-rollout-reload/public-receipt.json --case repaired
```

Healthy and repaired return `worker_observed` with matching actor, payload, and worker digests. The report identifies the source as `archived_receipt` and the score check covers presence and finiteness for each fixed token. The fault returns `blocked` at `publication` with exit code 10. To test a missing observation, copy the receipt, remove `sent_sha256` from the record labeled `fault`, and repeat the fault command with the copy. The synthetic variant returns `awaiting_evidence` at `publication` with exit code 20 and names the digest to collect. The original three-arm replay compares the fault and repair scores against the healthy control.

## Replay the AutoRLBench CUDA IPC bucket fault

Use the installed RC4 wheel and its matching source archive. From the download directory, extract the archive if needed:

```sh
tar -xzf rl_fault_proxy-0.2.0rc4.tar.gz
```

On Linux or macOS:

```sh
.venv/bin/python -I rl_fault_proxy-0.2.0rc4/examples/autorlbench-bucket-sync/check.py \
  rl_fault_proxy-0.2.0rc4/examples/autorlbench-bucket-sync/receipt.json
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -I .\rl_fault_proxy-0.2.0rc4\examples\autorlbench-bucket-sync\check.py .\rl_fault_proxy-0.2.0rc4\examples\autorlbench-bucket-sync\receipt.json
```

All three runs acknowledged two buckets. The healthy and repaired workers applied both; the faulty worker applied only the second, leaving `first.weight` unchanged. Expect `first_boundary: "worker"` only in the fault arm. The checker exits 0 when the three-arm comparison is verified, including the expected fault. This command replays recorded CUDA IPC evidence on CPU. [Case and GPU reproduction](../examples/autorlbench-bucket-sync/README.md)

## Use the verdict in CI

Pass `--exit-policy ci` before the input type. The command still prints its full report when it exits with 10 or 20. This policy applies to the archived replay commands in both previews.

| Exit | Meaning |
| --- | --- |
| 0 | The selected worker check or launch canary was observed within its declared scope. |
| 10 | A check is blocked. Read `observed_boundary` and `next_action`. |
| 20 | Evidence is missing, insufficient for the full observation, or outside the supported scope. |
| 2 | Invalid command, unreadable input, or rejected input before a report can be produced. |

The default `report` policy returns 0 for every emitted report, preserving existing callers that inspect `check_status` in JSON. Use `--format text` for a human-readable report.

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

With the RC4 wheel installed and matching source archive unpacked, run:

```sh
.venv/bin/python -m rl_fault_proxy.diagnostic_evidence diffusion-step \
  rl_fault_proxy-0.2.0rc4/examples/diffusion-lora-reload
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
