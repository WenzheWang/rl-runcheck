# Fixed-token BF16 ablation on A800

Equalizing BF16 projection row counts made vLLM prefill and decode agree exactly on eight fixed response tokens. Moving the actor's BF16 RMSNorm rounding after the weight multiply increased its mean absolute disagreement with rollout. This case tests those two interventions on one trajectory and does not measure generalization, training stability, or production throughput.

## Result

Qwen3-0.6B, GRPO actor checkpoint at step 50, one A800 80 GB PCIe, BF16, TP1, PyTorch 2.14.0+cu130, vLLM 0.33.0 Model Runner V2 in eager mode, FlashAttention 2, and HF actor with SDPA. Prefix caching is disabled. All 226 active worker parameter tensors matched the actor after accounting for vLLM's packed layout. The raw score uses the same effective vocabulary on all paths. The final baseline repeat was exact, native forced replay and the archived greedy decode were exact, and the largest residual between a native logprob and its FP32 log-softmax recomputation was below 0.000001.

| Arm | Decode vs actor mean / max absolute logprob difference | Prefill vs actor mean / max | Decode vs prefill mean / max |
| --- | ---: | ---: | ---: |
| Stock | 0.00869189 / 0.05840850 | 0.00144166 / 0.00634551 | 0.00856662 / 0.05838329 |
| Projection only | 0.00144166 / 0.00634551 | 0.00144166 / 0.00634551 | 0 / 0 |
| RMSNorm only | 0.01667725 / 0.05838019 | 0.00957626 / 0.04578567 | 0.00856662 / 0.05838329 |
| Both | 0.00957626 / 0.04578567 | 0.00957626 / 0.04578567 | 0 / 0 |

Projection only lowered the decode-versus-actor mean difference by 0.00725024. RMSNorm only raised it by 0.00798535. Both together raised it by 0.00088436 relative to stock. The mean absolute reduction from the joint arm was 0.00014925 smaller than the sum of the isolated reductions. Signed per-token shifts were additive. Absolute aggregation can show an interaction because the interventions shift the disagreement in different directions at different positions. The largest stock error was at response token 5. After applying both changes the largest error moved to token 6.

## Recompute the receipt

Install RunCheck and run this command from the source tree.

```sh
rl-fault-proxy check-logprob-ablation examples/qwen3-fixed-token-ablation/receipt.json
```

The receipt contains only paired differences, the checkpoint and trajectory digests, and the A/A maximum. The command returns the ordered per-token differences, absolute mean and maximum, each reduction from stock, and the interaction. Positive reductions indicate lower absolute error. The interaction equals the reduction with both changes minus the sum of the two isolated reductions. RunCheck checks the shape and arithmetic of the evidence. The original tensor and token records are required to establish the origin of a measurement.

## Repeat the device experiment

Use the [Inferact isolation workflow](https://github.com/Inferact/zero-mismatch-rl/blob/main/skill/guides/debugging-mismatch/01-isolate-the-side.md) and vLLM's native fixed-token replay. The [layer trace workflow](../../docs/layer-trace.md) can narrow the first differing operation before running the full ablation.

The collector is specific to single-GPU BF16 Qwen3 on SM80 with vLLM V2. Supply a privately retained or independently prepared local checkpoint bundle. The input directory has an `admission.json` with `checkpoint_sha256`, `fixture_sha256`, `effective_vocab`, and the full `weight_files` and `metadata_files` inventories. Each inventory item gives a file `name` and `sha256` under `model/`. A `fixture.json` supplies the frozen `prompt_ids`. The baseline observations JSON records the same checkpoint and fixture digests, eight response `token_ids`, their `prefix_sha256` list under `paths.decode`, and `reported_logprobs` in `paths.decode` and `paths.decoded_prefix_prefill`. Each prefix hash is SHA-256 of the UTF-8 JSON list of prompt IDs plus preceding response IDs, serialized with Python's default `json.dumps`. Pin the digest of the complete baseline observations file before launch.

```sh
cd examples/qwen3-fixed-token-ablation
PYTHONPATH="$PWD" python ablation_replay.py PREPARED BASELINE_JSON BASELINE_SHA256 NEW_OUTPUT_DIR
```

Use one scheduler-assigned GPU and the pinned Model Runner V2 environment. The collector first verifies the native forced decode against the natural greedy trajectory. The projection intervention applies the unchanged vLLM projection method with every input matrix padded to the full prefill row count, then selects the original rows. This covers QKV, output, gate/up and down in each layer, and the LM head. It leaves scheduler and cache behavior intact. The norm intervention changes only the HF actor's RMSNorm cast position. At every edited call it first verifies that the early-rounding expression equals the original output. The two interventions touch different paths. The collector checks this independence by comparing the unaffected scores exactly.

The device run used a 25-token prompt, a 33-row projection shape, 113 projection sites, 904 padded decode calls in each projection-enabled arm, and 113 changed RMSNorm sites in each norm-enabled arm. The GPU allocation took 132 seconds. The zero padding is an experimental control and its execution time should not be used as a production performance estimate. Keep the checkpoint, token IDs, native logits, and private score traces in the experiment environment. Only the paired differences are included in this case.
