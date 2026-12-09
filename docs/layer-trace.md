# Find the first difference on a fixed RL trajectory

Use this workflow when the rollout worker has the expected weights, yet its per-token logprobs differ across scoring paths or from the actor.

1. Freeze the checkpoint, tokenizer and effective vocabulary, prompt IDs, response IDs, and each scored prefix. Record the loaded weights, runtime, dtype, parallel layout, attention backend, cache settings, and execution mode. Match the capture worker to the worker that read back the active weights.
2. Capture the same logical prefix row through rollout prefill, rollout decode, and teacher-forced actor forward. A score for response token *i* uses the row for the last token of its prefix. Verify the input ID and position of each row and that instrumentation preserves the native scores. Compare equivalent activations in a common layout, including packed projections, rotary embeddings, attention output before projection, and the residual before normalization. Use the same causal mask and vocabulary support when comparing scores.
3. Compute the maximum absolute activation difference for each monitored stage and scored position independently. For the first differing stage, replay the operator twice with its weights, dtype, and matched input rows held fixed. Change one named variable, such as input row count. Record the difference between replay arms and each arm's residual against the actual activation. For attention, verify the visible K/V prefix before comparing two execution paths.
4. Review each pair independently. A reproduced prefill/decode control explains the checked stage and response position. The two actor comparisons may have their own first monitored difference. Check the actual residuals and, if the diagnosis motivates a fix, rerun the full native per-token score comparison after changing the path.

The CPU command checks the ordered summary and control arithmetic. Keep the source tensors, worker receipt, capture script revision and raw scores alongside it in the experiment environment. The hashes bind the receipt to the supplied specification. Independent verification of the original measurements requires the raw artifacts.

## Receipt and replay

`SPEC` uses schema version 1 and contains the checkpoint and trajectory SHA-256 hashes, the number of response positions, the ordered stage names, and the absolute tolerance. Choose the tolerance before capture. A tolerance of zero locates the first exact difference.

`EVIDENCE` uses the same schema version and hashes the canonical specification. Each of `prefill_decode`, `prefill_actor`, and `decode_actor` supplies one row per specified stage. Each row lists one nonnegative maximum absolute activation difference per response position. A control names its stage, zero-based response position, changed variable, maximum difference in shared inputs, observed and replayed output differences, and both replay residuals.

Run the synthetic example from the source tree after installation.

```sh
rl-fault-proxy check-layer-trace examples/layer-trace-spec.json examples/layer-trace-evidence.json
```

The example reports `divergence_reproduced` at `layer00.qkv` for response position 1. Each pair reports the earliest stage across all positions and the first divergence at each individual position. A valid receipt exits successfully whether it reports alignment, unresolved divergence, or a reproduced control. Malformed or misbound evidence exits with an error. Read each control's measured deltas and residuals before attributing a wider effect.

After a matched-input control reproduces the first operator difference, use the [fixed-token ablation case](../examples/qwen3-fixed-token-ablation/README.md) to test its effect on end-to-end logprob. Keep a repeated baseline and retain the combined arm when changing two factors.
