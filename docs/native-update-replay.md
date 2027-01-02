# Replay four vLLM weight-update cases on CPU

A rollout can use stale weights even when the update was sent. It can also leave too little evidence to decide whether the update applied. These four archived cases show how RL RunCheck distinguishes those two outcomes and follows a successful update through the first request and the first matching GRPO loss.

The original runs used Qwen3-0.6B in BF16 on two NVIDIA A800 GPUs, with one TP2 vLLM replica and CUDA IPC. The replay uses the published **v0.2.0rc5** wheel and the sanitized receipts in its matching source archive. Once you have the release files, a CPU with Python 3.10 or later can run this walkthrough offline. [Original case and evidence scope](../examples/a800-native-update/README.md) · [Implementation and validation](https://github.com/WenzheWang/rl-runcheck/pull/53)

## Verify and install RC5

From the [RC5 release](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc5), download `rl_fault_proxy-0.2.0rc5-py3-none-any.whl`, `rl_fault_proxy-0.2.0rc5.tar.gz`, and `SHA256SUMS` into a new directory. Open a POSIX shell in that directory and run the commands below. The release also includes a [reproduction guide](https://github.com/WenzheWang/rl-runcheck/releases/download/v0.2.0rc5/REPRODUCTION.md) with additional controls.

```sh
set -eu
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi
python3 -m venv rc5-venv
rc5-venv/bin/python -I -m pip --isolated install --no-index --no-deps --no-cache-dir \
  ./rl_fault_proxy-0.2.0rc5-py3-none-any.whl
rc5-venv/bin/python -I -c 'from importlib.metadata import version; assert version("rl-fault-proxy") == "0.2.0rc5"'
tar -xzf rl_fault_proxy-0.2.0rc5.tar.gz
```

## Run the four cases

The specification selects the expected candidate, change, attempt, and update. The matching receipt supplies the observations. Keep the receipt name and `--case` argument paired so any reported difference refers to the intended run.

```sh
set -eu
CLI=rc5-venv/bin/rl-runcheck
CASES=rl_fault_proxy-0.2.0rc5/examples/a800-native-update

replay_case() {
  case_name=$1
  expected_exit=$2
  actual_exit=0
  "$CLI" diagnose --format json --exit-policy ci native-update \
    "$CASES/spec.json" "$CASES/$case_name.json" --case "$case_name" \
    > "$case_name.report.json" || actual_exit=$?
  printf '%s: exit %s (expected %s)\n' "$case_name" "$actual_exit" "$expected_exit"
  test "$actual_exit" -eq "$expected_exit"
}

replay_case healthy 0
replay_case omitted_apply 10
replay_case missing_readback 20
replay_case repaired 0
```

Each report remains in the working directory. For one human-readable run, change `--format json` to `--format text` and call the command for one case. The [Quickstart](quickstart.md#use-the-verdict-in-ci) explains the exit policy.

## Interpret the result

| Case | What the archived evidence shows | Verdict | CI exit |
| --- | --- | --- | ---: |
| `healthy` | Both workers match update 0. The first request agrees with the trace, delivers 101 tokens, and contributes one matching trajectory to actual loss. | `aligned` | 0 |
| `omitted_apply` | Rank 1 reports its pre-update bytes for update 1. The first confirmed divergence is at worker readback. | `mismatch` | 10 |
| `missing_readback` | The record has no rank 1 readback for update 1. Collect that readback before deciding whether the new weight applied. | `missing_evidence` | 20 |
| `repaired` | Both workers match update 1 after reapplication. The matching first request delivers 179 tokens and contributes one matching trajectory to actual loss. | `aligned` | 0 |

Treat 10 as a confirmed mismatch in this set and inspect the named boundary. Treat 20 as a request to collect evidence. Both incomplete arms recorded zero delivered tokens and zero matching trajectories. With the default report policy, the CLI exits zero after emitting a report, so use `--exit-policy ci` when pass/fail depends on the exit code.

This checks consistency against the supplied specification and saved observations. The publisher-to-worker comparison uses one sampled projection shard per rank, and the trainer check follows one matching trajectory. Current device behavior, model-wide parity, and promotion decisions require separate evidence. See the [receipt documentation](../examples/a800-native-update/README.md) for digest handling and provenance.
