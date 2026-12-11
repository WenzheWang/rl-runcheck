# Replaying PiSSA request adapter routing

These examples use the diagnostic commands from this development checkout. From its repository root, install it into your Python environment with `python -m pip install --no-deps .`, then run the replay commands from the same directory.

Run the same offline CLI against the healthy, fault and repaired requests.

```sh
rl-runcheck diagnose --exit-policy ci request-adapter examples/vllm-request-adapter/healthy.json
rl-runcheck diagnose --exit-policy ci request-adapter examples/vllm-request-adapter/fault.json
rl-runcheck diagnose --exit-policy ci request-adapter examples/vllm-request-adapter/repaired.json
```

The expected exits are 0, 10 and 0. The fault first differs at `request_adapter`. The engine registers adapter ID 8 in every case. The faulty request schedules no adapter and the GPU prefill routes every observed token to the base model. The healthy and repaired requests schedule ID 8 and use it in the GPU prefill. A receipt with no execution observation exits 20 under the CI policy. A JSON `null` is an explicit base-model observation.

The collector binds observations to the same run, update, request and worker rank. It captures registration before generation and the scheduled request adapter from the worker. After the model forward it reads the GPU Punica token slots and resolves them against the worker's slot-to-adapter table. Fixed-prefix prompt logprobs independently distinguish explicit base requests from requests with the adapter.

## Reproduction scope

The recorded controls used an A800 80 GB and vLLM 0.33.0 V2 in BF16 eager mode, one request at a time, TP1, prefix caching disabled and a full initial prefill. The model was Qwen2.5-0.5B-Instruct with a generated rank-8 PiSSA adapter. Three fixed prompts per arm were scored. The maximum absolute logprob difference relative to the explicit adapter control was 0.1895682812 for the fault and zero for the repair. The fault and explicit base scores agreed exactly. The individual receipts here retain one request per arm.

`capture_pissa.py` accepts a directory with a residual checkpoint in `residual/` and its matching adapter in `adapter/`. Supply the pinned [AutoRLBench dispatcher source](https://github.com/Thinking-Space/AutoRLBench/blob/afbeca71dcb55b040d0d11e96bd146b985cafb89/tasks/infrastructure/verl_pissa_vllm_adapter_request/workspace/verl/verl/workers/rollout/vllm_rollout/vllm_async_server.py) as the second argument. The collector checks its Git blob before reproducing the request gate. Run in a new isolated vLLM process with `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1`, unique request IDs and the example directory on `PYTHONPATH`. The third argument is the output directory.

This case exercises initial prefill routing. Decode routing, concurrent requests, TP groups, different adapter versions reusing an ID, and equality of every adapter tensor have separate evidence requirements. The original four-update GRPO job and a time-to-diagnosis evaluation require separate runs.

## Same-ID adapter reload

Run the same CLI against the versioned receipts.

```sh
rl-runcheck diagnose --exit-policy ci request-adapter examples/vllm-request-adapter/reload/healthy-a.json
rl-runcheck diagnose --exit-policy ci request-adapter examples/vllm-request-adapter/reload/stale-a.json
rl-runcheck diagnose --exit-policy ci request-adapter examples/vllm-request-adapter/reload/repaired-b.json
```

The three exits are 0, 10 and 0. The stale request schedules the intended B artifact and uses the same adapter ID and GPU slot as the controls. The active CUDA weights still match A, so the first failing boundary is `worker_adapter_weights`. Missing active-weight evidence exits 20. The CLI reports a verified version only after all v2 checks pass.

A v2 receipt adds a trusted `adapter_binding` for the requested version, artifact digest, weights digest and measurement scope. Capture the artifact digest from the scheduled request descriptor. Separately, resolve the slot actually used by the initial prefill and hash the corresponding GPU tensors after the forward. The digest is meaningful for the declared layout, dtype and tensor set. This probe compares every targeted q_proj LoRA A/B matrix in a BF16 TP1 Qwen2.5-0.5B PiSSA adapter with the independently normalized checkpoint tensors.

Run `capture_reload.py ASSETS OUTPUT_DIR` in the same pinned vLLM V2 CUDA environment as the routing probe. It starts at A and creates B by changing the LoRA B matrices under the same ID. The stale control leaves vLLM's default same-ID cache behavior in effect. The repair explicitly sets `load_inplace=True` and is cross-checked against removing and reloading the adapter. The historical v1 receipt remains available for routing-only observations.

## Same-ID reload during decode

One A800 ran vLLM 0.33.0 in BF16 TP1 on Qwen2.5-0.5B-Instruct with a rank-8 PiSSA adapter. The driver admitted one request per arm, scored its prompt, then ran one decode step. While the request was still active, the driver loaded version B under adapter ID 8 before the third generated token. The request's original adapter artifact stayed bound to A. Each GPU forward reported its Punica slot and a digest of the 48 active q_proj LoRA A/B matrices. The collector independently normalized the same matrices from each checkpoint.

| Control | Planned versions | GPU-observed versions | CI exit |
| --- | --- | --- | --- |
| Fixed A | A A A A A | A A A A A | 0 |
| Load B with default same-ID cache behavior | A A B B B | A A A A A | 10 |
| Replace A with B using `load_inplace=True` | A A B B B | A A B B B | 0 |
| Evict A and reload B | A A B B B | A A B B B | 0 |

The stale arm first fails at `worker_adapter_weights` for zero-based generated token index 2. With the same token ID 1084, its logprob was −1.719308, compared with −1.525303 in the repaired arm. The fixed and stale arms produced identical token IDs and logprobs. The two B arms also agreed exactly across all five tokens under the same prefix history. The original request was preserved across the between-step operation. This experiment used an in-process engine with asynchronous scheduling disabled and retained the pre-swap KV cache.

```sh
rl-runcheck diagnose --exit-policy ci request-adapter-stream examples/vllm-request-adapter/inflight/stale-a.json
rl-runcheck diagnose --exit-policy ci request-adapter-stream examples/vllm-request-adapter/inflight/repaired-b.json
```

The first command exits 10 and identifies token index 2. The second exits 0. Removing the observed token tail at index 2 while preserving the plan exits 20 at `token_coverage`. Run `capture_inflight.py ASSETS OUTPUT_DIR` to regenerate the receipts using the setup above, `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1` and `VLLM_ENABLE_V1_MULTIPROCESSING=0`. Use the normalized checkpoint bindings and a pinned token plan when importing a report. The scope covers one request at a time on TP1 and the declared q_proj LoRA tensors.
