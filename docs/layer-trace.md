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

## Replay a specific actor or rollout comparison

Schema 2 accepts the comparisons actually captured. Set `pairs` to an ordered subset such as
`["prefill_actor"]`. Supply the original zero-based response indices in increasing order, for
example `"positions": [114, 218]`. Every recorded stage supplies one maximum per listed position,
in the same order. Keep a separate receipt for a scope with different measured stages or pairs.
Use `probe_scope_sha256` to bind the runtime, precision, operator, partition layout, instrumentation
and tested tensor slice to a stable, recorded profile. A layer receipt over one weight slice
requires independent checkpoint identity checks before drawing conclusions about the whole model.

A schema 2 control names its `pair` and records per-side residuals. For `prefill_actor`,
use `"replay_residuals": {"prefill": 0.0, "actor": 0.0}` only when both values were measured.
Read `reproduced_positions`, `unresolved_count` and `next_probe` for the experiment to run next.
The selector prioritizes the earliest monitored stage, then the largest remaining difference.
One successful control establishes reproduction at its own position in its own pair. Record each
tested variable once per pair, stage and position. If multiple interventions reproduce the same
outputs, `matching_experiments_by_position` retains all of them. A second matched position can
distinguish the experiments.

Controls at other positions in the current receipt are consulted automatically. To also
use a previous receipt from the same scope, supply its two original inputs.

```sh
rl-fault-proxy check-layer-trace current-spec.json current-evidence.json \
    --prior prior-spec.json prior-evidence.json
```

The command rechecks controls for that pair and stage. It records how many comparable
positions each variable reproduced and how many it failed to reproduce in `history.comparisons`.
Among variables still untried at the current position, it suggests one if it reproduced every
comparable historical position and every other contender with a success has a measured miss.
Unmeasured alternatives supply no negative evidence. The position being diagnosed is excluded
from historical counts for its own trajectory. Overlapping copies of the same experiment
at the same position count once. Conflicting outcomes at a donor position block reuse for
that pair and stage. An out-of-scope prior is identified in `history.prior_status`; comparable
controls from the current receipt remain available.

For example, if rows and columns both reproduce position 556, both remain plausible there.
If both are tested again at 694 and only rows reproduce the observations, history recommends
retesting rows at a new position. If the columns experiment at 694 is missing, the suggestion
is withheld. Recommendations apply within the same checkpoint and probe scope. The current
position retains an unresolved diagnosis until a fresh matched-input control reproduces it.

### Continuing after one attempted change

Read `next_probe` after recording the first replay. For example, suppose both row count and
vocabulary width reproduced a previous position. On the new position, the vocabulary-width
experiment matches the inputs and overall gap, but its actor output still differs from the
recorded actor output. If the measured distances are consistent, this is a measured miss.
The next action lists vocabulary width in `tested_without_reproduction` and names row count
in `suggested_change`. Add the row-count replay for this position and run the same command
again to check whether it reproduced the actual outputs.

A nonzero shared-input difference produces `inspect_inconclusive_control` with
`evidence_needed[VARIABLE]` containing `match_shared_inputs`. If the four measured output
distances cannot all hold, the requested action is `remeasure_outputs_and_residuals`.
When both issues exist, the report lists both. Correct that control in the next evidence
file before choosing another change. Successful controls at the same position still count.
If all historically supported variables have already failed here, `history.status` is
`no_untried_change`. Ambiguous or absent history leaves `suggested_change` out of the action.

### Keeping a second position actionable

`next_probe` keeps the earliest monitored divergence and prioritizes larger errors within
that stage. When it lacks a supported change, `runnable_probe` can name a different site.
A supported replay takes precedence over a `test_mixed_history` experiment. The latter names
one untried variable that reproduced elsewhere and also had a measured miss. Its counts
explain why testing that variable would distinguish the outcomes. Only a measured control
at the new site can confirm reproduction there.

Run the synthetic three-position example from the checkout.

```sh
rl-runcheck check-layer-trace examples/layer-replay-spec.json examples/layer-replay-evidence.json
```

Position 3 has the largest error and has already tried row count. The same change reproduced
at position 11. The report therefore lists a discriminating experiment at position 7, while
position 3 stays unresolved.

### Measuring several rows of one fixed linear call

The optional PyTorch collector accepts two complete 2-D operands, their native projection
callbacks and snapshots of the observed output columns. Give it one group of positions
already present in **both** fixed calls. Each tuple supplies the response position and its
original physical slot on the left and right. Positions from different prefill chunks with
overlapping slots require separate calls. The caller pins the weights, runtime, rank-local
column range and numerical policy in the probe scope and supplies the same execution context.

```python
from rl_fault_proxy.fixed_linear_replay import replay_linear_positions

controls = replay_linear_positions(
    pair="prefill_actor", stage="projection", changed_variable="row_count",
    rows=[(3, 5, 1), (7, 9, 6)], left_input=prefill_input, right_input=actor_input,
    project_left=prefill_projection, project_right=actor_projection,
    observed_left=prefill_snapshots, observed_right=actor_snapshots, column_start=0,
)
```

Each callback receives its full unmodified operand once. The helper selects the recorded
rows and column range after projection and returns one schema 2 control per position, in
the order supplied. Append the controls to the evidence and rerun `check-layer-trace`.
The offline checker itself uses the standard library.
