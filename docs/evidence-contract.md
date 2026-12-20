# Evidence contract v1

Manifests and evidence use strict JSON. The reader rejects duplicate keys, unknown structural fields, nonstandard NaN and Infinity, and type errors. Recipe `parameters` accepts an open dictionary. Model-construction semantics are outside the validator. Callers supply identifiers. A manifest hash detects mismatched inputs and does not authenticate evidence.

See the templates in `examples/`. Manifest fields:

| Field | Meaning |
|---|---|
| schema_version / run_id / backend | Version 1, run identity, and mock or import backend |
| model | Source model ID and explicit revision. The core does not download or load the model. |
| proxy | Candidate ID, update_scope, transformation recipe, and mapping_id |
| evaluation | dataset_id, development or heldout split, oracle_id, and checker_version |
| cases | Failure checks with mode, activation conditions, capabilities, exposure and checks |
| event_contract (optional) | Required for online events. Freezes the protocol and mode, expected ranks and rollout workers, algorithm, reward, sampling identity, and initial state window. |

Each check contains `metric` and at least one of `min` or `max`. Both bounds are inclusive and apply to every item in a list. The checker does not fit tolerances, use a mean in place of the worst observation or infer training stability. Empty lists and null mean missing. Within a valid case, a confirmed violation takes precedence over a missing metric.

Top-level evidence fields are `schema_version`, `run_id`, `manifest_sha256`, `origin`, `producer` and `cases`. Origin is synthetic or imported. Record the actual collector and version in producer. Cases are keyed by case ID:

```json
{
  "mode": "F",
  "activated_conditions": ["fixed_trajectory"],
  "capabilities": ["backbone_update", "full_optimizer"],
  "exposure": {"optimizer_updates": 1, "generated_tokens": 0, "wall_time_s": 1.0},
  "metrics": {"logprob_abs_error": [0.00001, 0.00002]},
  "mapping_valid": true,
  "skipped": false
}
```

Express minimum exposure in `optimizer_updates`, `generated_tokens` or `wall_time_s`. Missing required units mean uncovered. Count optimizer updates from actual events because an outer step can contain a different number of updates. The example budget is for synthetic tests and does not provide a general threshold for failures that appear around step 300.

The checker considers identity and structure, mapping or skip state, mode and activation, observed violations or missing metrics, and exposure. It can report an observed anomaly before the budget is exhausted when the necessary conditions were active. It ignores threshold violations from unrelated conditions.

The `heldout` field in this contract labels a split. It does not enforce access control or isolation. Keep held-out labels outside candidate search and use a separate independent evaluation run.

See [online event import](online-events.md) for the strict `event_contract`. The event header must match the plan. Import cannot shrink the expected rank set based on observed logs. Membership is declared by the collector and does not independently authenticate devices.

The verl aggregate [import spec](verl-file-import.md) binds the manifest and source fields without creating an event contract or fabricating events. It leaves exposure empty. Record counts and global step span do not count as evidence of successful optimizer updates, generated tokens or wall time.

## Additional provenance for real device integrations

For A5, record the framework revision, source change fingerprint, image, CANN, torch_npu and kernel versions, devices and topology, parallel layout, checkpoint, optimizer/RNG/scheduler, tokens and masks, policy version, proxy mapping, sampling, reward, dataset version and source logs. Bind each observation to its step and rank. The v1 hash does not cover these external files automatically.

Validate state equivalence before restoring across reduced model variants. A LoRA update covers the adapter and does not exercise full backbone and optimizer paths. The importer reports the scope it actually captured.

## Native GRPO worker restart receipt

`diagnose publication-roster` accepts
`rollout-grpo-worker-restart-summary/v1`. The
[archived example](../examples/publication-roster/a800-grpo-worker-restart.json)
binds a healthy run and a restart run to two TP2 rollout replicas on four A800s.
The paired effective configuration digests and sampled weight digests must agree.
The restart evidence binds the late rank-1 receipt to the retired worker and
compares its update and sampled weight with the new rank-1 readback. Both ranks
must have fresh incarnations on the target replica. The current roster must
contain both ranks on each replica at release.

The hold observations preserve scope and the before/after generation counter
snapshots per replica, with explicit admission, scheduler and token delivery
observations in each window. First-batch evidence preserves redacted request
and trajectory fingerprints, token counts and matching actual actor-loss rows,
including repeated occurrences if present. Replay checks the loss join within
each arm. Accounting sums elapsed seconds times allocated GPUs over parent
allocations and their heterogeneous components, including the preflight and
failed attempt.

The capture manifest digest identifies the four capture and verification source
files. The native verifier checks release-to-request order and joins each first
reply to the serving workers' captured request and weight digests. The archived
replay omits host clock epochs and raw serving-rank events. It recomputes the
within-arm request-to-loss join and bounds each recorded recovery interval by
its enclosing gate duration. Independent verification of the device observations
or original trajectory fingerprints requires the original captures. A confirmed disagreement is
`blocked`, missing observations are `awaiting_evidence`, and a complete match is
`worker_observed`. The default report policy returns 0 for each of those outcomes.
The CI policy returns 10, 20 and 0 respectively. Malformed input returns 2.
