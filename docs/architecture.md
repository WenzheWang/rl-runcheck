# Architecture and integration boundaries for RL RunCheck

**This repository recommends the next experiment based on fault evidence. The experiment owner decides whether to test a candidate change on the target model.** The training framework performs optimizer updates, the inference engine generates trajectories, and an independent evaluator holds the tasks used for evaluation. Keep the task, candidate, runtime versions, and decision evidence from each round so the next can reuse known triggering conditions.

See the full path from model selection and precision planning to actual updates, target acceptance, and policy reuse in the [end-to-end RL and RSI architecture](rl-rsi-end-to-end.md). This page covers diagnostic modules, experiment decisions, and the policy store.

![RL diagnostic policy execution, reuse, and independent evaluation](rsi-diagnostic-architecture.svg)

The top half shows how diagnostics use raw receipts to select the next check and reuse a policy under the same configuration after it passes the current comparison. The bottom half shows the release plan for independent evaluation. Numerical results from an experiment can update local diagnostic preferences. Expanding policy scope requires comparing quality and cost against a fixed troubleshooting procedure on new faults.

![Read-only diagnostics and separately reviewed text probe selection](rsi-module-architecture.svg)

Launch, text worker, and diffusion LoRA evidence produce the same read-only diagnostic record. A separate text forward experiment compares stock and matched scoring under the pinned profile and records the result in SQLite. The experimental preference can change after another trial. The reviewed choice uses the current operator decision for one exact evaluated round.

An independent evaluator can freeze a probe combination for held-out and target checks. The operator uses those results to decide whether to submit a retest or reuse a probe. [Supported evidence and scope](compatibility.md)

| Handoff | Deliverable | Current integration scope |
|---|---|---|
| Caller → training framework | Freeze model, task, reward, candidate, and runtime lock. The scheduler allocates devices. | The tool reads caller-supplied verl receipts. A separate bridge checks supported slime and SGLang capture artifacts. Matched requests after a real weight transfer require device evidence. |
| Training framework → two observability tools | Check training-rollout discrepancies using the same trajectories, tokens, and weight versions. Record phase durations, waits, and quality in the same update window. | a caller-provided parity collector localizes per-token discrepancies and a caller-provided runtime observer observes the run. Adapters consume the respective outputs and preserve missing fields when correlation is incomplete. |
| Observability tools and scheduler → this repository → evaluator | The repository combines evidence and costs across attempts. Evaluators verify the frozen candidate and held-out tasks. | `next-experiment` recommends keeping the candidate, collecting additional evidence, or testing the target. The caller handles job submissions, isolation of evaluation permissions, and approval for reuse. |

## Order of an RL experiment

| Priority | Task | Interface and decision criteria |
|---|---|---|
| P0 · Define the task | Identify the fault to recover from or the full RL window to shorten. Freeze checkpoint, tokenizer and chat template, task set, reward, group size, thresholds, budget, and allowed changes. | Manifest, community_models, and migration capture/diff. The evaluator preregisters held-out tasks. Check template, EOS, truncation, environment returns, and loss mask even when the tokenizer matches. |
| P0 · Align model and layout | Look first for smaller weights with the same architecture, then consider target-shape replay or selective depth pruning. Compare attention, experts and Top-K, shared experts, empty experts, and update scope. | plan-layout checks candidate pools for actor, rollout, and the local reference, reward, and critic. It supports explicit within-DP EP grids. Heterogeneous ETP, pipeline stages with different shapes, and cross-rack placement need an actual backend rank map. |
| P0 · Admit the runtime and get the first update | Pin image, driver, CANN, framework, and device model. Check device visibility, HCCL groups, model registration, and loading, then run a fixed batch of trajectories. Verify old-policy sampling, scoring, actual optimizer step, publication, and sampling with the new version. | check-launch consumes ordered events with a run ID and configuration fingerprint and returns the last reached milestone if evidence ends early. Use a synchronous canary for the first comparison. Measure in-flight trajectories, policy age, drops, and retries separately on async production paths. Map sharded or quantized weights to a common logical representation first. |
| P0 · Check numerical and task quality | Hold state and tokens fixed when comparing rollout, old logprobs, and reference logprobs when needed. Check loss and gradients, clip and KL, reward, and task accuracy individually. For PPO, check critic, returns, and GAE. For GRPO, check complete and zero-variance groups. | parity_bridge reads the first discrepancy and same-logits replay. operator_gate compares forward outputs and specified gradients. paired_quality compares success rates on matched fixed questions. Check actual curves for continuous reward, length bias, and training stability. |
| P1 · Locate the end-to-end bottleneck | Measure wall time, valid tokens, device count, and device-hours for matched tasks without a profiler before localizing with a short trace. Check actor microbatches, packing, recomputation, and communication. Break down rollout prefill, decode, tail latency, and KV. Measure environment wait and weight transfer separately. | compare-performance compares consecutive update windows and computes the union of overlapping intervals separately for each role. Remeasure weight transfer, idle time, and reward after changing colocation, pool separation, or parallel groups. allocation-cost recomputes scheduler costs. |
| P1 · Choose a change | Prioritize a single change that explains end-to-end wait. For MoE, check actual tokens per rank, dispatch/combine, redundant weights, and gradient return. For low precision, record storage, compute, and accumulation precision and scale synchronization. | select-probes evaluates probe combinations on the development set. One check may detect a known anomaly while two observations are needed to localize its trigger. Add a new operator to the development queue when the actual execution path shows a bottleneck. |
| P2 · Retest and reuse | Freeze the candidate and run the independent held-out evaluation. Restore the target model, topology, long sequences, and the fault's training stage. Check end-to-end quality and cost together. | next-experiment recommends keeping, measuring further, or retesting on target. The recovery path must cover checkpoint, optimizer, data cursor, random state, policy version, and in-flight sampling. The experiment owner and original framework handle scaling, retries, stopping, and publication. |

## How diagnostic policies carry forward

`rsi-forward` addresses the question **Why do logprobs differ on the same trajectory after the weights and scales arrive?** The controller reads transport integrity and numerical differences separately from the device receipts. If transport fails, report the earliest evidenced fault boundary. If weights match and per-token differences exceed 0.001, propose a controlled experiment that changes the actor scoring path. Always preserve the original actor-rollout differences.

1. **Fix inputs for comparisons.** The checker accepts the supported CUDA IPC receipt format for software MXFP8 decoding to BF16. It checks checkpoint files, trajectories, weight states, and hashes for the candidate actor calls. Compare the same fixed answer token by token across variants. Greedy generation can diverge, so compare actor and rollout on the trajectories each variant actually generated.
2. **Use paired results to update policy.** The candidate must meet the threshold across all required readings and reduce both maximum and total fixed-answer error. After a pass, a subsequent diagnosis with the same profile and comparable evidence can favor that forward path. If a new stock receipt meets the threshold, retain the default path. Revoke the preference if the candidate regresses under the same conditions. Keep the previous record when evidence is missing.
3. **Evaluate improvement on new faults.** Localize faults on jobs held out from development with both the original troubleshooting process and the inherited policy. Record first correct localization, false positives, misses, and inconclusive results per fault. Account in both groups for time from fault receipt to first correct localization, failed retries, and all allocated device-seconds. A matched-budget comparison measures any savings from skipping repeated experiments. Changes to the training policy or weight transfer method also require target-task reward and stability comparisons.

Record job status, the last observed stage, and root cause separately. A canceled job with no first update is incomplete. Existing exit records and saved artifacts can guide initial troubleshooting. If the first update never started, observe the stage after the last confirmed milestone. Reestablish policies with fresh evidence after framework or probe changes.

### Reviewed diagnostic selection

`--next-recipe` reads the experimental preference. For operational diagnostic advice, the caller can instead use `--reviewed-diagnostic --owner-decision PATH` with the current decision at a path fixed by the operator. The selector returns a plan and leaves launch and activation to the caller.

The owner supplies a JSON object with `schema_version` set to `1`, `action` set to `approve` or `revoke`, and the `scope_sha256`, `judge_sha256`, and `round_id` from the reviewed comparison. Set `round_sha256` to `contracts.canonical_hash(result["round"])` for the complete round emitted by the comparison command. Record `evidence_ref` and `evidence_sha256` for the independent review material. The selector checks the round's content hash and identity against the local history. The external review and its evidence remain the operator's responsibility.

Later experiments do not replace that selection. Updating the operator-controlled current file to `revoke`, or removing it, returns to the stock probe if the receipt is admissible. A changed scope, implementation, or record invalidates an old approval. Keep the current path and its write permissions with the operator. A caller that substitutes a copy of an archived approval requires an external authority to enforce withdrawal. The experimental history and a reviewed diagnostic decision do not authorize changes to production policy.

### Local forward admission profile

The data owner prepares the profile from independently verified runtime and source records before reviewing the receipts. Pass its JSON path to `rsi-forward`, `python -m rl_fault_proxy.forward_loop`, or `python -m rl_fault_proxy.diagnostic_evidence worker` with `--profile PATH`. Supply your own profile. When it is omitted, the worker command returns `check_status: unsupported` and the forward commands return `next_action: use_original_workflow`. The profile digest binds diagnostic history to the approved configuration. Verify native execution on the target device with separate evidence.

| Field | Value |
|---|---|
| `schema_version` | Integer `1` |
| `scope` | Worker receipt transport identifier `real verl CUDA IPC value+scale named-buffer transport; BF16 materialization` |
| `runtime` | Object with nonempty strings for `device`, `torch`, `transformers`, and `vllm`. These values must match the corresponding receipt fields. |
| `checkpoint_manifest` | Object mapping `config.json` and `model.safetensors` to SHA-256 digests |
| `base_script_sha256`, `stock_script_sha256`, `matched_script_sha256` | SHA-256 digests for the base, stock, and matched sources. The stock and matched digests must differ. |
| `operator_source_sha256` | Nonempty object mapping operator source basenames to SHA-256 digests |
| `paged_config` | Object with positive integers `block_size`, `fa_version`, and `num_splits`, five positive integers in `cache_strides`, and a finite positive `scale` |
| `stock_probe`, `matched_probe` | Distinct labels using letters, digits, underscores, periods, or hyphens. `.` and `..` are invalid. The labels identify the probes in output. |

Write digests as 64 lowercase hexadecimal characters. Keep the profile and original receipts together in your local evidence archive and use the same profile for a comparable baseline and candidate.

## Feature ownership

| Owner | Responsibilities | Handling upstream changes |
|---|---|---|
| This repository | Experiment definitions, small-to-large model alignment, parallelism and budgets, run and policy identity, quality evaluation, regression cases, and promotion evidence | Evidence fields are versioned and historical receipts can be replayed. Report missing evidence for precision, reward, or device-hours. |
| Adapters | Translate same-run logs, weight receipts, native traces, and cost records into a common protocol and retain original file hashes | upstreams checks new commits on specified branches. migration compares the functions, dependencies, and configurations actually used. Run affected regressions on a candidate stack before accepting it and updating the runtime lock. |
| Upstream | Training scheduling in verl/slime/verl-omni, training state in FSDP/Megatron, serving in vLLM/SGLang, kernels in CANN/Triton, and capture in msProbe/msprof | Contribute reusable observation points, operators, and backend fixes to the repository that executes them. This repository retains reproducible issues and regression tests. Record the upstream commit and removal criteria for temporary patches. |

Current support includes a full-model and layer-pruned study runner, verl file and event capture, Inferact method archive import, and Slurm parent-job replay. The project also has a slime/SGLang bridge and an msProbe adapter. Track public source review, parseable logs, and native RL completion on target hardware separately. Unattended scheduling, native low-precision updates on the target, and independent held-out gains on naturally occurring late faults still need measurement.

Account for resources by parent job and retain unknown values for missing AllocTRES or shared jobs that cannot be apportioned. Token-level comparisons bind snapshot, request, and token position. The one-time `heldout_once` settlement relies on an evaluator-controlled fixed directory. Candidate programs that can access the entire workspace require isolation through a separate account or service. [Long-run resilience simulation](resilience-design.md) · [Evidence contract](evidence-contract.md) · [Pretrained study runner](pretrained-study.md)

## Code boundaries for the first open-source release

**The public interface submits evidence, recomputes results, and selects the next check.** Keep one installable repository and one CLI. The core uses the standard library for device-independent contracts, evaluation, and policy logic. Framework collectors map framework-specific versions, stages, and raw artifacts to common evidence. Each adapter owns its framework dependencies. This allows third parties to verify cases on CPU and contribute a backend independently.

| Order | Current implementation | Minimum change and acceptance criteria |
|---|---|---|
| Unify evidence semantics first | `worker_readback.inspect` checks transport and per-token values, `launch_trace.audit_canary` checks launch stages, and `tool_benchmark.assess` summarizes tool results. | `diagnostic_evidence` already exports launch, text worker, and diffusion receipts as the same v1 record. Original entry points still return their full outputs. Tool scoring and Slurm costs retain existing contracts. |
| Extract common logic when adding the second adapter | A caller-supplied profile pins deployment metadata. `forward_candidate` holds the required observation layout and tolerance for the supported transport protocol. | Reuse core policy code for additional paths and define evidence conversion and matching rules for each protocol. Test compatibility boundaries with version mismatches and negative numerical cases. |
| Separate diagnostic preferences from promotion before wider release | The `forward_loop` SQLite store records experimental comparisons. The opt-in reviewed selector reads a separate operator decision for one immutable round. `heldout_once` depends on an evaluator-controlled directory. | The evaluator retains questions and labels. The operator selects or withdraws a reviewed diagnostic round at the pinned decision path. Expansion to other environments and production activation require separate evaluation and operational approval. |
| Require installability for open-source release | The public preview has an Apache-2.0 license and synthetic cases. CI checks source builds, offline installation, and synthetic replay on Linux with Python 3.10 and 3.12. | CI retains commit-specific acceptance manifests and both distribution packages. Record device support separately for each runtime stack. |

The smallest first-release contribution consists of a minimal receipt with provenance, a runnable reproduction command, and an evidence-based result. Before release, have someone outside development complete that path from the installed wheel and a second contributor integrate a receipt type. If that exposes a need to change training scheduling or evaluation internals, fix the interface before adding backends. Upstream repositories own training engines and low-level fixes. This repository maintains CLI and data field compatibility.
