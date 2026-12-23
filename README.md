# RL RunCheck

**Find the first discrepancy in an RL rollout update from saved evidence.** RunCheck compares the parameter the actor intended to publish, the payload sent, the worker's active weight, and the policy that served the first requests. The offline CLI reports what it checked, what is missing, and what to inspect next. Python 3.10 or later is sufficient for offline replay.

[Download v0.2.0rc2](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc2) · [Quickstart](docs/quickstart.md) · [Reproducible cases](docs/cases.md) · [Version history](docs/releases.md)

![Saved rollout evidence goes through an offline check and gives the engineer a failed boundary or the evidence to collect next.](docs/rl-run-overview.svg)

Replay a two-replica rollout receiver decision offline with the [receiver admission diagnostic](examples/rollout-receiver/README.md), or trace the sampled tensor through the [NCCL publication diagnostic](examples/nccl-publication/README.md).

## See a fault and its repair

In a controlled Qwen2.5-0.5B-Instruct experiment on one A800, the actor intended to publish a new BF16 parameter and the sender transmitted the previous value. The worker loaded that payload and acknowledged the update. RunCheck located the first mismatch at publication. After republishing the intended parameter, all five fixed-token rollout logprobs matched the healthy control again. [Case, inputs, and CUDA IPC reproduction](examples/bf16-rollout-reload/README.md)

On the current development build, diagnose the fault directly from the public receipt:

```sh
rl-runcheck diagnose --format text bf16-reload examples/bf16-rollout-reload/public-receipt.json --case fault
```

The report stops at publication because the sent digest differs from the actor's intent. The [offline tutorial](docs/quickstart.md#replay-through-the-current-cli) runs the healthy and repaired controls and a synthetic missing-payload case. [Released RC2 replay](docs/quickstart.md#replay-the-bf16-fault-and-repair)

To see how the same approach applies to faults reported upstream, [replay two AutoRLBench faults offline](docs/cases.md#replay-a-fault-from-upstream). One receiver acknowledges both weight buckets and loads only one. In the other case, vLLM registers a PiSSA adapter and the rollout request still uses the base model.

The development build also replays a [two-rank Ascend NPU IPC capture](examples/ascend-tp2-weight-update/README.md). RunCheck distinguishes an old shard sent to TP1, a correct shard omitted by TP1, and an old first-request version with both rank weights correct.

On three Ascend 950DT devices, a [controlled HCCL rollout gate](examples/ascend-optimizer-gate/README.md) consumes a real optimizer update. The caller holds rollout if a TP rank still uses the old shard or omits its readback.

A [native MXFP8 case](examples/ascend-mxfp8-scale/README.md) shows how a stale scale changes the output even when quantized value bytes match.

## Check your own rollout update

### Standard capture directory

Use the [released RC2 wheel](docs/quickstart.md#run-an-installed-wheel) when the capture root contains numbered `update-*/` directories with `plan.json` files. You can pass the capture root or an attempt directory with a direct `update-capture/` child. Add `--step` when several updates are present.

```sh
rl-runcheck diagnose --format text capture ./run-output --step 1
```

Read the selected update, verdict, and next action together. RC2 exits with 0 when it produces a report, including when the report identifies a fault or missing evidence. [Standard directory layout](docs/launcher-update-capture.md#diagnose-a-saved-directory)

### Native GRPO launcher directory

Use the development wheel on a saved native GRPO `job-JOB_ID` directory. The same command reads the launcher phase and exit record before the first publication receipts arrive, then checks the full TP readbacks when the receipts are available.

```sh
rl-runcheck diagnose --format text --exit-policy ci capture ./job-42
```

A recorded launcher failure returns 10 and identifies the log to inspect. Incomplete publication evidence returns 20. If you have the matching A800 GRPO restart receipt, append `--restart-receipt ./restart-summary.json` to check whether the first batch entered actual loss exactly once and to recompute this Slurm parent's card time. An unsettled bill leaves the verified diagnosis intact. [Native GRPO directory and verdicts](docs/launcher-update-capture.md#diagnose-native-grpo-restart-publication)

### Raw rollout admission archive

Use the [current development wheel](docs/quickstart.md#replay-through-the-current-cli) for the supported single-server verl and vLLM admission probe archive. Its `run-JOB_ID` directory contains `guard/events/*.jsonl` and `checkpoint.sha256`. Pass the archive's job ID and use step 2 for this probe.

```sh
rl-runcheck diagnose --format text --exit-policy ci capture ./run-42 --job-id 42 --step 2
```

The report identifies the observed boundary and what to inspect or collect next. For CI, the development wheel returns 10 for a confirmed fault and 20 when required evidence is missing. [Admission archive layout](docs/launcher-update-capture.md#diagnose-a-saved-rollout-admission-probe) · [CI exit codes](docs/quickstart.md#use-the-verdict-in-ci)

## Pick the next check

- <a id="use-a-single-receipt-to-decide-what-to-check-first"></a> **Audit one rank or a synchronized set of ranks.** [Choose a diagnostic input](docs/workflows.md#diagnose-one-receipt).
- <a id="localize-and-test-a-fixed-token-mismatch"></a><a id="use-prior-results-to-choose-the-next-parity-experiment"></a> **Weights agree but token scores differ.** [Find the first monitored layer mismatch and use other positions to select a replay](docs/layer-trace.md) or [compare two forward probes](docs/workflows.md#compare-two-forward-probes).
- <a id="inspect-a-live-rollout-update"></a> **Check a live capture or final allocation cost.** [Inspect an ongoing update](docs/launcher-update-capture.md#inspect-a-capture-while-training-runs) or [recompute verl updates and Slurm accounting](docs/replay-acceptance.md#recompute-observed-rl-updates).
- **Prepare a saved attempt for replay.** Review its capture, configuration references, and Slurm parent bill, including failures before the first update. [Audit an attempt](docs/launcher-update-capture.md#audit-an-attempt-for-replay)
- **Verify the first update after a checkpoint restore.** Replay A800 GRPO and PPO receipts, including the two-rank control where the global loss denominator stayed correct despite duplicate consumption. Replay Ascend GRPO to follow the restored checkpoint through request abort, loss inputs and the next weight publication. [A800 recovery](examples/a800-resume-update/README.md#two-rank-fixed-input-comparison) · [Late replies](examples/a800-resume-update/README.md#late-rollout-replies-across-updates) · [Ascend launcher](examples/ascend-grpo-launcher/README.md)
- <a id="run-paired-development-probes"></a> **Replay a different failure.** [Find a case by symptom](docs/cases.md).
- **Check what a result covers.** [Evidence formats and platform support](docs/compatibility.md) · [Architecture and evaluation boundaries](docs/architecture.md).
- **Check a rollout request after a failed pause.** [Replay the abort, scheduler, and recovery evidence](examples/a800-resume-update/README.md#pause-failure-and-owned-request-abort).
- **Check the first request after an Ascend rollout engine resumes.** [Replay the scheduler abort and recovery](examples/ascend-scheduler-abort/README.md).
- **Choose a tool for collecting evidence.** [TrainCheck, vLLM, msProbe, and RL-Insight](docs/related-work.md).

Use the [case contribution guide](CONTRIBUTING.md#contribute-a-reproducible-fault) to report a reproducible failure with a healthy or repaired control. Use the [security policy](SECURITY.md) for reports that contain sensitive information.
