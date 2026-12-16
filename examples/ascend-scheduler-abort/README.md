# Ascend scheduler abort and resume

One Ascend 950DT ran Qwen3-0.6B in BF16 with TP1, eager execution, vLLM 0.32.0 (`5df63a7`) and vLLM-Ascend `b3b82c137`. The test opened a streaming request with a budget of 128 generated tokens. After one token reached the caller, the probe submitted an abort for the internal ID. The scheduler reported `FINISHED_ABORTED`, removed the request from active scheduling, and recorded one generated token. After explicit pause and resume, the planned first request returned four tokens and four logprobs.

The [saved receipt](receipt.json) replaces run and request identifiers while preserving the observed values and their relationships. It covers the rollout engine. The [trainer-level contract and synthetic example](../a800-resume-update/README.md#pause-failure-and-owned-request-abort) show how to supply the admission guard, optimizer update, publication, and worker loss observations.

## Replay from an installed wheel

Run this from the source distribution or repository root with the wheel installed.

```bash
rl-runcheck diagnose --format text --exit-policy ci resume-update examples/ascend-scheduler-abort/receipt.json
```

The archive returns 0. Removing the scheduler record returns 20 at `scheduler_terminal`. A mismatched internal ID, an active request at termination, a crossed run, or incomplete first-request logprobs returns 10 at the corresponding stage.

For a new capture, fix the original request cap and planned first-request length. Record the submitted internal ID digest, capture its terminal state and generated token count before resuming the engine, then record the actual first-request ID and token and logprob counts. Attach the run ID to each observation at collection time.
