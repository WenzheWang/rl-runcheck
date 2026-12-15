# Trace a saved optimizer checkpoint through rollout

A trainer can save the correct checkpoint and deliver the right CUDA IPC buffers while one rollout rank skips a load. RunCheck checks the full transport first and then reads the sampled active parameter. The report checks the boundaries in order and identifies the affected rank where available.

```bash
rl-runcheck diagnose --exit-policy ci checkpoint-publication \
  examples/checkpoint-publication/receipt.json --case blocked
rl-runcheck diagnose --exit-policy ci checkpoint-publication \
  examples/checkpoint-publication/receipt.json --case repaired
```

The example uses synthetic receipts. The first command exits 10 and identifies rank 1 at `worker_readback`. The second exits 0 after checking both active shards, the first native execution, and the cache-reset control. Missing required evidence exits 20. Malformed or cross-update evidence exits 2.

## What to retain from a launcher

| Boundary | Evidence |
| --- | --- |
| Saved optimizer checkpoint | Reconstruct the complete model on CPU, hash the exported tensor names, shapes, dtypes and raw digests, and record the saved optimizer step for each DP rank. |
| Actor and CUDA IPC | Retain each actor export, packed IPC and receiver manifest for the same update. |
| Rollout gate | Keep each sampled pre-repair and repaired rank digest, worker identity, native rejection, and token counters. |
| First request | Match the response and both actual worker executions by request and scheduler IDs. Retain a second fixed-prompt request after clearing the cache. |

Use `pack.py ATTEMPT CHECKPOINT_AUDIT.json > receipt.json` for a launcher that emits the full-checkpoint receipts. The checkpoint audit must come from a CPU reconstruction of the saved model. Each manifest hash uses the canonical JSON mapping from tensor name to shape, dtype and SHA-256. The packer reads launcher output and a checkpoint audit without opening model weights. It preserves available evidence when a repair or request receipt is missing.

The A800 case used one GRPO optimizer step for Qwen3-0.6B with FSDP2, BF16 and vLLM TP2. The launcher published the updated weights through CUDA IPC. An independent CPU reconstruction from the persisted checkpoint agreed with the actor and IPC manifests for all 311 tensors. A skipped rank-1 load blocked the native request and generated zero tokens. The repaired request and the cache-reset control produced the same eight tokens and native logprobs. Loaded-weight checks cover one sampled parameter on two TP ranks. The archived case uses native request receipts for that comparison. The corresponding OTLP span was unavailable.
