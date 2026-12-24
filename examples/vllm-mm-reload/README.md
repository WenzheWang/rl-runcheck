# Replay an A800 multimodal reload failure

[vLLM issue #67088](https://github.com/vllm-project/vllm/issues/67088) reports a first-request failure after reloading Qwen2.5-VL weights. This case records a single A800 running Qwen2.5-VL-3B-Instruct with vLLM 0.33.0 and PyTorch 2.14.0+cu130. The process generated 32 tokens from a fixed image and prompt, reloaded the same local checkpoint, reset the prefix cache and submitted the same request. The first post-reload request failed in `gather_mm_embeddings` with a native encoder-cache miss.

The healthy run added `llm.llm_engine.reset_encoder_cache()` after the prefix-cache reset. Both responses contained the same 270 input token IDs, 32 returned token IDs and finish reason. This control exercises the offline `reload_weights` path. IPC `finish_weight_update`, changed weights, scheduler/worker cache contents and actual training loss fall outside the observations.

Run with a wheel built from source that includes this case. The replay needs only the three case directories from the matching source distribution.

```sh
rl-runcheck diagnose --exit-policy ci --format text capture examples/vllm-mm-reload/healthy
rl-runcheck diagnose --exit-policy ci --format text capture examples/vllm-mm-reload/fault
rl-runcheck diagnose --exit-policy ci --format text capture examples/vllm-mm-reload/missing
```

| Directory | Input | CI exit |
| --- | --- | ---: |
| `healthy` | Observed RPC completion, explicit encoder-cache reset returned, first request completed | 0 |
| `fault` | Observed RPC completion, explicit encoder-cache reset omitted by the launcher, first request failed | 10 |
| `missing` | Derived from the healthy receipt by removing the cache-reset and request-terminal observations | 20 |

RunCheck selects this layout when the directory contains `vllm-mm-reload.json`. The schema `vllm-mm-reload-capture/v1` stores one attempt under `run_id`. An optional `--job-id` must match this identifier. Each stage records an observed call completion, a known omission or a failure. An absent stage or a submitted request without a terminal outcome reports missing evidence. A phase with a recorded native failure remains blocked if an earlier observation is missing. The default exit policy returns a report for every valid input.

The two hardware receipts are reduced from phase JSONL and the original engine log. The launcher runs `reload_weights`, resets the prefix cache, optionally resets the encoder cache and emits the next-request event only after those calls return. The fault receipt adds the native cache-miss classification from the same attempt's engine stack. The provenance fields record hashes of the original phase log, runtime log, launcher and checkpoint manifest. Input and response hashes use compact UTF-8 JSON arrays for token IDs and SHA-256. The replay checks the normalized record, and verification against the source hashes requires the original files. Unknown returned-token counts remain null, even when a native failure is known.
