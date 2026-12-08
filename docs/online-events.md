# Online RL event integration and checks

`rl-events/v1` defines events for a synchronous online training window. It links rollout, reward, optimizer updates on each training rank, and weight synchronization acknowledgments from rollout workers to provide verifiable S/L event evidence. Training execution and verification of the actual model, reward algorithm, and hardware are separate.

## Synthetic examples

Run from the repository root and use fresh output directories.

```bash
export PYTHONPATH="$PWD/src"
python -m rl_fault_proxy.demo_events artifacts/events-healthy
python -m rl_fault_proxy import-events artifacts/events-healthy/manifest.json \
  artifacts/events-healthy/events.jsonl --out artifacts/events-healthy-import
python -m rl_fault_proxy verify-events artifacts/events-healthy-import \
  --source-trace artifacts/events-healthy/events.jsonl
```

The healthy example uses synthetic records for two training devices and four global updates. Expect the first three checks to pass, full_optimizer to be uncovered, and the overall result to be uncovered. The example runs without training processes.

```bash
python -m rl_fault_proxy.demo_events artifacts/events-late --scenario late_nonfinite
python -m rl_fault_proxy import-events artifacts/events-late/manifest.json \
  artifacts/events-late/events.jsonl --out artifacts/events-late-import
```

Expect exit status 1 and anomaly (synthetic) from the last command. The example records 300 successful updates and reports nonfinite values on attempt 301. It stops before applying that update, so exposure remains 300. The checker reports the anomaly even while reward increases and the example's budget of 400 updates is unmet. The 300/400 figures illustrate this case.

`--scenario stale_policy` creates an anomaly where an older version remains in use after synchronization. A verified result from `verify-events` confirms reproducibility across source files, evidence, and reports. Model training correctness requires separate evidence.

## Freeze execution conditions in the plan

The manifest for an event task must set `backend=import` and define the `event_contract` fields below.

| Field | Meaning |
|---|---|
| protocol / mode | rl-events/v1 and the S or L verification mode for the window |
| expected_train_ranks | Expected training ranks, fixed independently of which records arrive |
| expected_rollout_workers | Rollout workers that must acknowledge weight synchronization |
| algorithm_id / reward_id / sampling_id | Versioned identities for algorithm, reward, and sampling configurations |
| initial_state_id / initial_policy_version | Provenance identifiers for the initial state and policy version |
| initial_optimizer_step | Initial global optimizer count, which is excluded from this window's exposure |

`make_header` requires the supplied values to match the plan. The header also binds the canonical SHA256 of the full manifest, run_id, update scope, provenance, and collector version. The collector declares identity and mapping_valid. Matching strings alone are insufficient to establish model or state equivalence.

## Recorder interface

`EventWriter(path, header)` creates a new JSONL file and immediately writes run_start. The writer belongs to the PID and thread that created it. Route events from multiple ranks through this single writer.

```python
from rl_fault_proxy.event_writer import EventWriter

# make_header(manifest, ...) constructs the header from the frozen event_contract.
with EventWriter(new_trace_path, header) as events:
    events.emit("rollout", rollout_payload)
    events.emit("reward", reward_payload)
    for rank_payload in collected_rank_updates:
        events.emit("optimizer_step", rank_payload)
    events.emit("weight_sync", sync_payload)
```

The example shows the event capture API with illustrative hook points. Record the outcome after the component that owns the state completes the action. For asynchronous work, wait for completion before recording success. Return rank-local observations to one recorder through the existing communication layer. RPC, background threads, and training collectives are outside this library.

A normal exit writes completed. An exception from the caller writes failed and preserves the original exception. `finish` can set completed/failed/interrupted explicitly. `close` closes the file without finalizing the run. Each line is flushed without an fsync durability guarantee. An I/O failure ends writes without retry or append. Resume with a new window, a new file, and an explicit initial state identity.

## Events per window iteration

| kind | Required payload |
|---|---|
| rollout | iteration, rollout_id, policy_version, generated_tokens, sample_count |
| reward | iteration, rollout_id, reward_id, reward_count, mean_reward |
| optimizer_step | iteration, rollout_id, rank, applied, from_policy_version, to_policy_version, optimizer_step, nonfinite_count, measurements |
| weight_sync | iteration, policy_version, acknowledged_rollout_workers |
| run_end | status, and optionally reason |

`iteration` starts at 0 within each window, independently of the historical outer step. Each iteration allows one rollout batch, one reward record, one optimizer event per expected rank, and one synchronization acknowledgment. Gradient accumulation microsteps belong outside optimizer_step. Async, pipelining, rollout replay, and independently branching rank updates require different semantics from v1.

`measurements` contains finite scalars or null, such as grad_norm, policy_kl, and clip_fraction, which map to metrics such as train_grad_norm. Missing values remain null. For NaN or Inf, the collector sets nonfinite_count>0 and uses null for affected measurements to produce valid JSON. Use the reserved nonfinite_count field outside measurements to preserve the checker's count.

## Checks and exposure

- Check rollout, reward, and update identities and counts, along with synchronization order.
- Verify that applied, optimizer count, and source and target policy versions are consistent across the expected ranks.
- Count one global optimizer_updates entry only when every expected rank records a consistent applied=true update, regardless of device count.
- Count only exposure within the current window. Establish later rollout use of new weights from actual synchronization evidence.
- generated_tokens is the producer's declared count in the unique rollout record. wall_time_s measures the recorder window.

The main metrics are trace_complete, protocol_error_count, policy_version_error_count, failed_run_count, train_nonfinite_count, completed_online_cycle_count, reward_mean, and the train_* measurements. Each case sets its thresholds and minimum exposure. A rising reward does not override stability checks.

The default example checks completeness, failure flags, protocol order, numerical values, and version relationships. If you remove controls, limit conclusions to whether the retained metrics meet their criteria.

## Truncation, faults, and scope

Missing or duplicate sequence numbers, timestamps moving backward, malformed records, or extra data after the termination record end suffix analysis and set trace_complete to null. The checker retains anomalies from the valid prefix. An apparently healthy short prefix provides evidence for that prefix alone.

Well-formed events with inconsistent order or bindings produce protocol or version anomalies. The anomalies establish a contract violation, which can also result from incorrect collector integration. Hardware, operator, and algorithm causes require separate evidence. A finished failed window carries an explicit failure flag. An interrupted window remains incomplete.

The online_event_trace condition means a valid header exists. observed_online_cycle means at least one complete, consistent cycle was observed. complete_event_trace means the file was validly terminated. The capabilities rollout_event/reward_event/optimizer_step_event/weight_sync_event indicate the presence of the corresponding observations. Model semantics require independent verification.

The importer covers event observations. backbone_update, full_optimizer, parameters, gradient tensors, and optimizer state are outside its scope, as are reward correctness, policy inference behavior, routing coverage, actual device membership, and training convergence. The plan declares S/L mode. Fault coverage depends on actual exposure, state, and an independent oracle.

The importer accepts regular files up to 64 MiB and 100000 records, with at most 1 MiB per record. It retains the raw-byte SHA256 and rejects files that change during import. Retain the raw trace separately. The import directory contains common evidence, reports, and events-receipt. `verify-events` reimports and compares all derived JSON and Markdown. Its integrity check is unsigned and cannot detect a coordinated rewrite of all files.
