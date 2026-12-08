# Execution contract for the RL resilience simulator

This standard-library discrete-event simulator uses a virtual clock to catch state errors in RL recovery. Runs are `synthetic`. They do not exercise neural networks, reward improvements, actual HCCL/UB recovery or hardware stability. Existing evidence-import and training interfaces remain unchanged.

## Ownership boundary

The core owns scenarios, fault domains, event scheduling, the reference recovery machine and the independent checker. The framework owns models, optimizers, communication groups, inference engines and real checkpoints. Device-backed integration requires an adapter and a pinned framework revision.

Public entry points in `src/rl_fault_proxy/resilience/`:

- `scenarios.make_scenario(name: str, seed: int = 17) -> dict` and `SCENARIOS`
- `simulator.run_scenario(scenario: dict, *, unsafe: str | None = None) -> dict`
- Returns `scenario`, `events` and `report`. Input remains unchanged. Events and reports use strict JSON.
- `unsafe` is for sensitivity tests. It supports `disable_fencing` and `publish_before_ack` and must be visible in the report.

Use `python -m rl_fault_proxy.resilience` with `list`, `run`, `campaign` or `replay`. Outputs go to a new directory with inputs, events, verdict, virtual timeline and hashes. A pass covers the simulation only, and work with an untriggered condition or incomplete execution cannot pass.

## Ownership and invariants

| Entity | Owner and lifetime | Invariant |
|---|---|---|
| Worker | Coordinator assigns a monotonically increasing generation on replacement | Messages from fenced generations cannot mutate recovered state. |
| Request | Unique request ID, fixed group ID, candidate position and policy version | Attempts may repeat. The final candidate commits once and cannot disappear silently. |
| Token prefix | An attempt owns volatile progress. Storage owns the acknowledged prefix. | Restore only a fully verified durable prefix. Generation alone does not make data durable. |
| Candidate group | Freeze membership before execution and wait for completion before training | Reject missing or duplicate candidates and wrong policy versions. |
| Weights | Separate staging from active state and freeze the required recipients | Publish after all required load acknowledgments. A restored worker verifies state before accepting requests. |
| Training state | Checkpoint holds full reference state. Only committed updates can be recovery points. | Restore model version, optimizer count and consumed groups together without double counting. |
| Checker | Rebuild facts from events and terminal state | Healthy and repaired cases pass. Disabled fencing and premature publication trigger their own invariants. |
| Event loop | Order by tick and stable sequence. Seed affects only declared jitter. | Replay is deterministic. max_events and max_ticks are finite. Time or event exhaustion is uncovered. |

The default uses small groups and short deterministic token prefixes. It does not create large models, provision worker processes or reserve hardware per virtual node.

The first simulator supports 1–8 rollout workers, 1–8 groups, 1–8 candidates per group and 1–32 tokens per candidate. It pins sampling weight version 1 with no online multi-version publication. Seed changes order for events at equal ticks and priority. Faults retain priority over regular events. The simulator stores short token ID lists and SHA-256 digests, modifies the sequence under fault and records detection after rechecking on restore. This proves only the simulated integrity boundary.

`domain_partition` keeps workers alive, delays completion messages and fences old generations through the watchdog. Late messages may arrive after reconnection and must be rejected. It simulates a shared message-boundary partition. The target must have in-flight work. Post-training exits or corruption after candidate commit are uncovered.

## Initial scenarios and acceptance

Cover healthy execution, rollout worker exit, worker stall, shared-domain partition, unavailable prefix storage, interrupted weight publication, late old attempts, corrupted durable prefix and trainer exit. Every fault requires a runtime `fault_injected` event with target, domain and ordering. A partition affects at least two workers in the same domain. Recovery must follow state changes and resubmission.

The result includes `origin=synthetic`, verdict, named checks, actual fault and completed group counts, effective updates, generated, durable and lost token counts, recovery events, virtual-tick measurements and uncovered scope. It has no fabricated throughput, elapsed hardware seconds, utilization or reward gain.

Tests cover deterministic same-seed replay, input immutability, normal and faulty scenarios, seed variation, invalid configurations, untriggered faults, budget limits, rejection of stale messages, durable-prefix requirements, receipt-based publication, group integrity and the recovered consumption ledger. The two unsafe controls must fail for stale generations and early publication respectively.

## Coverage that requires a real framework

Framework RPC, threads and collectives, CANN and driver faults, storage durability under power loss, numerical restoration of optimizer and RNG state, model rewards, target-scale capacity and wall-clock recovery require tests on the actual framework call paths.
