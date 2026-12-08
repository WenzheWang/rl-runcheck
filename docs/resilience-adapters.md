# Integrating resilience checks with verl and slime

## Current scope

The framework-independent simulator defines faults, a reference state machine, observations and checks. The training framework owns models, optimizer, rollout engine, communication groups and actual checkpoints. Validate real recovery at the framework's actual call sites with a pinned revision and execution configuration.

The current delivery includes a standard-library discrete-event simulator and replayable evidence. The verl, verl-omni and slime recovery executors remain unimplemented. Existing verl metric import and gradient capture address separate evidence paths.

Start with the existing verl or verl-omni path and capture real sampling, reward, training and weight publication. Use the same fault contract for a subsequent slime integration. The core does not need either framework or convert between their checkpoint formats.

## Integration layers

| Layer | Responsibility | Acceptance evidence |
|---|---|---|
| Topology and fault | Describe devices, processes, nodes, switch domains and role ownership, with fault and recovery order | Affected members and observed state changes, including failed injection attempts |
| Recovery coordinator | Stop new requests, fence old attempts, replace workers, restore state and reopen traffic | Generations, membership, versions and observed post-recovery progress |
| Framework adapter | Call native cancel, rebuild, load and restore APIs and capture acknowledgments | Pinned framework SHA, backend and layout. Reject unsupported operations explicitly. |
| Persistence | Distinguish send, write, commit and acknowledged durability | Complete generation manifest and required state. Async return alone does not establish durability. |
| Checks and observation | Verify requests, groups and training commits, and correlate work, hardware and time | Event ledger and model observations. Monitoring cannot commit recovered state. |

Adapter events should record run, framework and code identity, request or group ID, attempt and generation, role and membership, policy version, event order, stage and artifact ID. Observation and durability acknowledgment are separate event types.

## Relevant designs

| Reference | Useful mechanism | What this project should verify |
|---|---|---|
| [FoundationDB Simulation](https://apple.github.io/foundationdb/testing.html) | Virtual clock, fault composition, deterministic replay and reused state-processing logic | Connect the independent reference model to actual framework control paths. |
| [verl Ascend rollout_elastic](https://github.com/verl-project/verl-ascend-recipe/blob/8b0316e4e336830860c9c1670832e5001ddbd90f/rollout_elastic/workers/rollout/fault_tolerance/progress/progress_checkpoint.py) | Request and attempt IDs, token and logprob accumulation, policy and continuation rules | The pinned save call is fire-and-forget. Check durable boundaries, backlog and stale messages. Flush interval alone does not bound lost tokens. |
| [slime training_recovery](https://github.com/THUDM/slime/blob/e3b669fd1919b12e9c30749cbb11becfd6a271ce/slime/ray/training_recovery.py) | Separate queue receipts from model and optimizer rollback, then release retained replay after checkpoint commit | Use actual consumption and replay points with compatible backend and checkpoint formats. |
| [AReaL checkpoint_pointer](https://github.com/inclusionAI/AReaL/blob/7d685f5c87abbadf5ade6df44ad2a2cb316f283c/areal/utils/checkpoint_pointer.py) | Immutable generations, validation before switching the restore pointer | Reject partial saves and verify all required state before loading. |
| [Belayer](https://github.com/Zhou-jiecheng/Belayer) and [RLBoost](https://www.usenix.org/system/files/nsdi26-wu-yongji.pdf) | Preserve environment, request progress and useful prefixes | The simulator covers token prefixes. Real KV, environment snapshots and tool-call deduplication need additional evidence. |
| [RLInsight](https://github.com/verl-project/rl-insight) and [MindCluster](https://github.com/Ascend/mind-cluster) | Correlate task roles, queue, device and link health | Connect real traces and metrics on a compatible A5 stack, then verify recovery separately. |

The references are design inputs, checked through 2026-11-30. They do not establish hardware validation by this tool.

## Implementation priorities

1. Detect stalls and slow workers. Add progress for generation, rank steps, sync and queueing to heartbeats. Define timeouts per role and load.
2. Contain faults by process, instance, parallel group and shared domain. Fence old instances after replacement.
3. Retain completed work. Distinguish generated and durable tokens, resume complete candidate groups, rebuild real request KV and handle policy mismatches.
4. Roll back training state and consumption together. Restore model, optimizer, RNG, consumed groups and replay boundaries.
5. Measure recovery through meaningful progress. Record the first valid update after failure, lost work, effective throughput, fixed-example numerical checks and reward.

## Device acceptance

- Inject at real generation, commit, sync and save boundaries of the target framework.
- Run a failure with the corresponding guard disabled and then restored. The checker must catch the intended invariant.
- Run healthy, rollout-failure, trainer-failure and sync-failure cases with real RL. Report observed reward and effective updates.
- Report scope precisely. Process exit does not exercise device reset. Single-node HCCL cannot cover cross-node UB. CPU virtual time cannot establish long-running hardware stability.
- Compare logical outcomes across frameworks. For recovery seconds and throughput, match the model, task, hardware and layout.

The current simulator validates reference behavior. Multi-process adapters, model training, A5 alert integration and long-running real recovery require separate acceptance.
