# Architecture and integration boundaries for RL RunCheck

**RunCheck reads saved evidence and recommends the next check.** The training framework updates the model, the inference engine generates trajectories, and the scheduler allocates devices. The experiment owner chooses which additional evidence to collect or which probe to run.

![Read-only diagnostics and separately reviewed text probe selection](rsi-module-architecture.svg)

The launcher collector publishes immutable records. `diagnose capture` selects a job and update from those records and reuses the same checks as explicit launch inspection. The terminal audit adds Slurm accounting. [Capture and inspection flow](launcher-evidence-flow.svg) · [Directory and status contract](launcher-update-capture.md#diagnose-a-saved-directory)

The [live admission benchmark](launcher-update-capture.md#measure-live-admission-overhead) verifies the samples that reached every trainer rank before comparing a gated run with the native update path. It reports whole-step timing alongside the weight-update interval.

The [targeted readback comparison](launcher-update-capture.md#compare-full-and-targeted-worker-readback) starts with the launcher's independently captured live worker roster. A late readback can have the expected tensor digest and still belong to a retired worker. RunCheck returns the affected replica and TP rank, which an evaluator can use to request a targeted reread. The launcher keeps generation paused until all declared slots are current. The comparison separately measures the repair readback, release of both replicas, and billed GPU time, with fixed training trajectories and repeated controls.

When the launcher prewarms an external evaluator, it runs the synthetic check once in the server process that will make the live diagnosis. The startup receipt verifies that process and remains separate from the live publication. RunCheck continues to check the live readbacks. The job accounts for startup work from allocation through exit.

For an offline vLLM multimodal reload, `diagnose capture` reads a single-attempt receipt and reports the weight reload RPC, prefix-cache reset, explicit encoder-cache reset and first repeated request separately. The cache-miss case uses the earliest native exception to suggest the next check. [A800 fault, healthy control, and missing-evidence replay](../examples/vllm-mm-reload/README.md)

For saved colocated vLLM admission probes, the same `diagnose capture` command accepts
the dedicated `run-JOB_ID/guard/events` layout. The admission adapter pairs trainer
and server pause edges and keeps the old request's cumulative generated tokens and
final delivery count distinct. The versioned report also records the resumed worker
loss, publication and first-request observations. [Admission capture contract](launcher-update-capture.md#diagnose-a-saved-rollout-admission-probe)

Launch, rollout weight, derived state, text worker and diffusion LoRA evidence produce the same read-only diagnostic record. Rollout diagnostics compare each declared rank and report how much of the synchronized update was observed. A component diagnosis checks the active source parameter, packed buffer and fixed-input output against a scoped cold load. An optional text forward experiment compares stock and matched scoring under a pinned profile and saves the paired result. The reviewed choice requires a current operator decision for that exact comparison.

An independent evaluator can freeze probes for held-out and target checks. The owner decides whether to submit a retest or reuse a probe after reviewing quality and cost. [Detailed policy review flow](rsi-diagnostic-architecture.svg) · [End-to-end RL workflow](rl-rsi-end-to-end.md) · [Supported evidence and platforms](compatibility.md)

Request adapter diagnostics check the registered IDs, the scheduled request and the GPU prefill routing separately. The pinned vLLM collector owns worker instrumentation. The offline checker owns evidence validation and the first unverified stage. [PiSSA request adapter case](../examples/vllm-request-adapter/README.md)

For a versioned adapter receipt, the experiment owner pins the artifact and expected weight digest to a declared engine layout. The collector records the scheduled artifact separately from the weights in the GPU slot used by the request. The checker can then distinguish a wrong artifact, a routing failure and stale weights under an unchanged adapter ID. [Same-ID reload controls](../examples/vllm-request-adapter/README.md#same-id-adapter-reload)

An in-flight receipt records the original request artifact and the planned adapter version for each generated token. RunCheck checks prefill and decode separately and binds the GPU weight digest to the slot used by each forward. The report identifies the first mismatch or missing token and retains each sampled token ID and logprob. The [async keep case](../examples/vllm-request-adapter/README.md#async-keep-across-a-same-id-update) extends this boundary across a paused old request and a newly queued request under one adapter ID. [Earlier between-step controls](../examples/vllm-request-adapter/README.md#same-id-reload-during-decode)

| Handoff | Deliverable | Current integration scope |
|---|---|---|
| Caller → training framework | Freeze model, task, reward, candidate, and runtime lock. The scheduler allocates devices. | The tool reads caller-supplied verl receipts. A separate bridge checks supported slime and SGLang capture artifacts. Matched requests after a real weight transfer require device evidence. |
| Training framework → two observability tools | Check training-rollout discrepancies using the same trajectories, tokens, and weight versions. Record phase durations, waits, and quality in the same update window. | a caller-provided parity collector localizes per-token discrepancies and a caller-provided runtime observer observes the run. Adapters consume the respective outputs and preserve missing fields when correlation is incomplete. |
| Observability tools and scheduler → this repository → evaluator | The repository combines evidence and costs across attempts. Evaluators verify the frozen candidate and held-out tasks. | `next-experiment` recommends keeping the candidate, collecting additional evidence, or testing the target. The caller handles job submissions, isolation of evaluation permissions, and approval for reuse. |

The offline `diagnose native-update` adapter checks an independently selected candidate, attempt and update across publisher, IPC, native worker readback, first request, trace and actual loss. Keep the publisher specification separate from the receipt. Downstream evaluators can reference the same evidence. [Scope, four device observations and exit codes](../examples/a800-native-update/README.md)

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

### Select an experimental probe before collection

Use `rsi-forward PREFLIGHT --preflight --profile PROFILE --state-dir HISTORY` when the worker scoring probe has not run. The operator supplies a version-1 receipt with `phase: before_collect`, the observed `runtime`, `checkpoint_manifest`, `scope`, and `base_script_sha256`, and `collector` with `kind` (`stock` or `matched`) and the observed `script_sha256`. `planned_contract` pins `axis: 1`, `group: 32`, `value_format: E4M3FN`, `scale_format: E8M0`, `materialization: BF16`, and `parallelism: TP1`. Only this exact software MXFP8 staging path is admitted. The operator verifies the selected probe file against the profile before launch.

An admitted receipt with no eligible history selects the stock probe. Out-of-scope observations and unreadable or invalid history return to the original diagnostic workflow. History is opened read-only. It is tied to the profile and implementation hash, so replay the immutable comparison inputs under the current judge after changing the implementation. An eligible matched-first run can collect its own worker and per-token evidence with no stock run for that trajectory. A comparison that changes the historical preference still requires paired evidence from the same trajectory. The sequence is **read-only exact-history preflight → eligible matched or stock first probe → fresh worker receipt and per-token scores**. The command plans a diagnostic action and does not start a job or promote a recipe.

### Audit a vLLM weight update

Run `python -m rl_fault_proxy check-vllm-weight-update SPEC EVIDENCE` on CPU. This adapter takes a captured native vLLM `checksum` response and observes one rank of a direct parameter update. Keep the producer's native output under `worker.response`, and capture actor intent and the bytes supplied to the transfer, both hashed in the worker's layout. The spec names the `worker_id`, `update_id`, `policy_version`, vLLM `rank` (`dp0:pp0:pcp0:tp0` for a single rank), selected unprefixed `parameters`, and `first_requests`. Request sequence numbers order the collector's observations. Concurrent request scheduling order requires a separate execution trace. Both files use `schema_version: 1`.

For an offline example, run `rl-fault-proxy check-vllm-weight-update examples/vllm-weight-spec.json examples/vllm-weight-evidence.json` from the source distribution. This synthetic case verifies one parameter and two requests. Changing a request's `policy_version` to `v0` reports `first_boundary: requests` even though all parameter digests agree. [Synthetic spec](../examples/vllm-weight-spec.json) · [Synthetic evidence](../examples/vllm-weight-evidence.json)

The evidence has `actor` and `transfer` with `checksums`, `worker` with `response`, and a `requests` array of completed execution observations with `request_id`. Read the four stages in order: **actor intent → bytes sent → active worker checksum → first executed requests**. Each stage or request supplies `worker_id`, `update_id`, `policy_version`, and a sequence from the same collector. The first request versions must be independently observed at execution. For a controlled BF16 canary with one changed parameter, an execution-side digest can distinguish registered policy versions when the two values differ. A caller-supplied version tag alone is insufficient. The CLI reports the first unverified boundary and exits with status 1 if the configured coverage is incomplete or disagrees. Additional checksums in the native response are counted separately from the selected parameters. LoRA, quantized layout transformations, multiple workers, and native version propagation across async replicas require separate receipts. [vLLM Weight Checker](https://docs.vllm.ai/en/latest/training/weight_updates/weight_checker/)

For a synchronized update with rank-local request observations, use `python -m rl_fault_proxy.diagnostic_evidence vllm-weight-update-group SPEC EVIDENCE`. The outer spec uses `schema_version: 1`, `run_id`, `update_id`, `policy_version` and a `ranks` map of expected rank-local specs. The evidence uses `schema_version: 1`, the same `run_id` and `update_id`, and a `ranks` map of captured rank-local receipts. Declare expected ranks from the run topology before collection. Group v1 requires separate request evidence for each declared rank.

The group result reports declared, observed and missing ranks alongside each observed rank's last verified stage and next check. A missing rank leaves coverage incomplete. A demonstrated mismatch blocks the update even if another rank has no receipt. A malformed or foreign receipt invalidates the group. A pass covers the selected parameters and request observations on the declared ranks. Extend capture separately for async token-version ranges, derived buffers, LoRA and quantization scales.

When TP ranks share one logical engine output, use `rl-runcheck diagnose vllm-weight-update-group SPEC EVIDENCE` with group `schema_version: 2`. The spec declares `first_requests` at engine scope. Each nested v1 rank spec keeps `first_requests` empty, and its evidence keeps `requests` empty. Group evidence adds `engine_requests`, with each request bound to the update and carrying its `request_id`, collector `sequence`, `token_count`, and native `weight_versions`. The spans must cover the generated tokens in order. The report keeps rank-local checksum results and the engine's request result separate. [Ascend TP2 case](../examples/ascend-tp2-weight-update/README.md)

### Audit a publication roster

The [publication roster check](../examples/publication-roster/README.md) checks the
readback boundary across multiple rollout replicas. It uses one publisher manifest with the
expected digest and worker incarnation for each replica and TP rank. Its offline report bounds
the output to counts and the first affected coordinate per finding. The launcher remains
responsible for freezing the roster, collecting receipts and deciding whether to resume work.
Use the vLLM group check to follow worker evidence into native request execution.

The same command accepts an [archived coordinator recovery](../examples/publication-roster/README.md#replay-a-coordinator-restart).
The archived freeze acknowledgement and reopened verification replies bind the
ordered rejection and fresh verification to the committed scope and roster.
Device projection counts are bound to each worker slot before the crash, after
the stale rejection, and after the fresh readback.
This evidence describes a local coordinator process restart. The live launcher owns request admission.

The [native GRPO recovery case](../examples/publication-roster/README.md#native-grpo-recovery-case)
extends the same CLI to a saved summary from the regular launcher on two A800 GPUs.
The diagnostic checks the reported rejection count, separates generated from delivered
tokens while paused, checks the reply to the first admitted request against the current policy, and reports
whether the actor loss inputs contain one unambiguous match. The caller retains the
original rank and trajectory events for independent recomputation.

For the two-node A800 case, the launcher records the first replies and actual
actor loss inputs in one job receipt bound to the two verified release gates.
The synchronous A800 hook records parent, actor update, publication and rank at
actual loss and seals the receipt before the next publication. The directory
diagnostic keeps a later launcher exit visible alongside completed loss evidence.
For an [interruption before sealing](../examples/publication-roster/README.md#first-loss-interruption-before-sealing),
the collector can archive the existing update-bound rows. The report preserves
the verified publication and lists observed and missing actor ranks. An explicit
unsealed snapshot includes the row count for each observed rank and keeps the
whole batch unverified even when every rank has written a micro-batch. A policy
mismatch or repeated consumption remains visible alongside that coverage.
Post-exit collection also records malformed JSONL lines and incomplete tails
while retaining other validated events. When the launcher leaves no exit
receipt, settled components from the same Slurm parent can confirm termination.
The dependent Slurm job adds the parent's terminal component rows. `diagnose
capture JOB_DIR` reads the receipt offline. It reports the settlement separately
so a pending bill cannot hide a verified release, rejected stale receipt, or
confirmed consumption.

The [native apply omission case](../examples/publication-roster/README.md#native-apply-omission)
checks a sampled rank-1 write in the same launcher. It distinguishes stale active bytes
from absent readback, checks both token counters during each rejection, and follows
the repaired publication through the first reply into one actual actor loss input.
A separate Tempo WAL replay corroborates that reply through its token fingerprint.

The [two-replica GRPO case](../examples/publication-roster/README.md#two-node-grpo-publication-gate)
exercises two host-local TP2 replicas under one four-rank actor. The launcher checks
all ranks against the same full publication before releasing either replica.
The saved summary records zero generated and delivered tokens on both replicas
during both holds, then follows one first reply per replica into actual actor loss.

The [Ascend replica comparison](../examples/publication-roster/README.md#ascend-tp2-replica-comparison)
uses two and four native TP2 rollout replicas with the same BF16 projection and
fixed request. The offline CLI checks that the rank roster is complete before
reopen and that stale or absent readbacks leave both generation and delivery at
zero. The receipt records recovery phases and reconciles container and reserved
card time, including failed attempts. This independent rollout scope ends at
the first reply per replica.

### Replay a rollout receiver decision

The isolated vLLM probe checks the publication lease at the receiving process before native submission. The offline diagnostic compares the native counters and reports the earliest observed rejection or missing receipt. [Receiver admission example](../examples/rollout-receiver/README.md)

### Replay a sampled NCCL publication

The offline checker follows each published tensor from the NCCL sender to both receiving workers, through CUDA IPC and into native active-weight readback. It audits the gating outcome and the first request under the selected version. [NCCL publication example](../examples/nccl-publication/README.md)

### Audit an active derived buffer

Use `rl-runcheck diagnose derived-state RECEIPT` when a backend transforms a source parameter into a packed tensor used by an operator. A `derived-state-receipt/v1` contains a target scope and optional `cold_reference`, `active` and `previous` observations. Collect the reference from a separate cold load of the target update. Each observation carries the scope and any collected SHA-256 digests for the source weight, derived buffer and output on one fixed input.

An MXFP8 execution scale belongs in the derived-state observation. The [Ascend MXFP8 canary](../examples/ascend-mxfp8-scale/README.md) reproduced two updates where the E4M3 value bytes matched but a stale UE8M0 scale changed the output. Its evidence is scoped to the native linear reload and matmul.

The scope pins the run, component, rank, update sequence, runtime, layout and input. The reference and active measurements must match all scope fields. An optional earlier observation must match the same context and have a smaller update sequence. Each observation identifies its retained capture by SHA-256 and a record name within that capture. RunCheck rejects reuse of the same observation across roles. The collector is responsible for verifying those references and establishing that the reference came from a separate cold load.

RunCheck reports `matches_previous_derived` when the active derived bytes differ from the cold load and match the declared earlier observation. The check uses byte equality and reports its first failed or missing boundary. [Captured stale and repaired controls](kimi-k3-kda-derived.md#replay-the-device-receipts-offline)

For a TP2 model-level comparison, keep the KDA readback per rank and match each live update to a separate cold checkpoint. The engine supplies the policy-version spans and token scores used for the request-level comparison. The [Kimi K3 TP2 case](kimi-k3-kda-derived.md#two-native-tp2-ipc-updates) establishes healthy native IPC updates. Its [single-rank omission](kimi-k3-kda-derived.md#controlled-omission-on-one-tp2-rank) shows why a complete C request-version span cannot establish that every packed KDA buffer changed to C. Rank-tagged source and packed digests locate the fault; a deterministic engine response digest corroborates the fixed-prompt output difference.

Both hardware case bundles include nested normal CLI receipts. From the source distribution, `python scripts/verify_release_wheel.py --wheel WHEEL --out NEW_DIRECTORY` replays those receipts offline through the installed wheel. Its checks cover the declared async adapter requests, all six scoped KDA rank/layer components per arm, and missing-evidence outcomes. They do not imply whole-model or undeclared-rank coverage.

The [Kimi same-process recovery case](kimi-k3-kda-derived.md#block-resume-and-repair-in-the-same-workers) places the component check between weight publication and KV wake. The caller keeps the rollout paused when the rank-local derived digest is stale, invokes the native refresh hook and repeats the readback before waking generation. First-request version spans and fixed-token scores then validate the resumed worker.

A separate [native HCCL receipt](../examples/ascend-qwen-hccl.json) covers a small two-layer BF16 Qwen2 with generated weights, one sender NPU and one TP1 rollout NPU. For two updates, the digest of the sender's actual `lm_head.weight` input matches the declared tensor, active worker and independent cold load. The first resumed request records the engine's policy version, and eight fixed-token scores match each cold load. The wheel verifier replays both updates through `vllm-weight-update-group` and checks exit 20 when the first request evidence is missing. [vLLM-Ascend weight-transfer guide](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/rl.html#weight-transfer)

The [TP2 HCCL receipt](../examples/ascend-qwen-tp2-hccl.json) uses the same reduced Qwen2 configuration with one sender NPU and two rollout NPUs. The fault skips one rank's application of `lm_head.weight` after the HCCL receive completes. Both ranks receive the new tensor, but the group audit locates the stale shard at rank 1's `worker` boundary even when the first completion reports the new policy. A separate fixed-token request scores the output change. Retransmitting the same payload to the same workers restores both shard digests and the fixed-token scores to the cold reference. The installed-wheel check replays the healthy, stale and repaired updates and treats missing rank or completion observations as incomplete evidence.

The [optimizer-to-rollout admission experiment](../examples/ascend-optimizer-gate/README.md) adds an actual head update before the HCCL transfer. The caller uses the two rank-local checks before resuming the paused engine. After resume, the first engine request supplies execution evidence for the group report. A failed shard check or missing readback leaves the caller paused. The offline CLI replays the observations independently of the live engine.

### Verify the first trainer update after restoring a checkpoint

The framework owns loading the checkpoint and updating the model. [The GRPO and PPO receipts](../examples/a800-resume-update/README.md) describe one observed synchronous update from checkpoint 50. They record which state was restored, which samples came from the restored policy, which inputs reached each worker loss, and whether sampled optimizer entries advanced. The read-only diagnostic compares the sample sets and worker row multiplicities, then verifies the effective token denominator and commit step. It reports the first failed stage or missing observation through the same JSON and text CLI used for other saved evidence.

The `resume-update-pair/v1` receipt compares a continuous update and a resumed update on two data-parallel ranks. The experimental probe freezes the same trajectories, response masks and rewards before recomputing logprobs, advantages and, for PPO, values and returns. The auditor matches the rows observed at each worker loss with trainer dispatch and checks their occurrence counts across ranks. It sums rank-local loss tokens, checks the denominator used by every loss call, and independently recomputes the committed token count from mask ranges. It also checks sampled optimizer steps and pre-update parameter identity per role and rank. The comparison concerns the captured first update. The rollout engine's ability to regenerate the same tokens is a separate experiment.

The [A800 first-update gradient case](../examples/a800-mb2-gradients/README.md) follows the gradient entering Autograd, the previous FSDP2 buffer, the retained gradient and fixed-token scores after AdamW. A matched backward cut followed by a differing endpoint selects the segment to inspect. In the 5390 witness, saved operands and native dK/dV match and each changed dQ reaches 5425. A separate control compares independent A/A and A/B updates with the same pinned dO and verified readback. The case replay recomputes local pair eligibility and fixed-token distances from sanitized observations. The recovery gate uses checkpoint identity, actual consumption, loss normalization and optimizer-step consistency. Logprob remains diagnostic. [Gradient and scoring boundaries](mb2-gradient-boundaries.svg) · [Operator diagnosis and recovery acceptance](first-update-verification.svg)

The `resume-update-async/v1` receipt checks a recovery cohort captured on one data-parallel rank in the first resumed update. It compares three independently observed counts per logical ID: rollout admission, trajectory writes, and actual worker loss. A repeated admission or write stays visible even when loss consumes each planned trajectory once. The loss stage checks the observed effective token denominator. Each stage must identify the same run, checkpoint, update and target DP rank. This diagnostic reads saved observations. The framework still owns dispatch, queue policy and the optimizer step. [Receipt and CLI example](../examples/a800-resume-update/README.md#asynchronous-recovery)

The `resume-update-late/v1` receipt joins two adjacent loss cohorts after one restore on one data-parallel rank. It checks late-delivery scope, ordered queue readbacks, repeated trajectory IDs and response-mask digests at the next loss. The denominator has its own result because a repeated sample can replace a different sample with the same number of active tokens. Each applied wave requires observed readback of all attempted keys. A write-suppression control needs a recorded post-boundary queue snapshot. [Late rollout replay](../examples/a800-resume-update/README.md#late-rollout-replies-across-updates)

The `resume-update-abort/v1` receipt follows one owned rollout request through a pause error, closed admission, abort submission, the scheduler terminal state, and a recovered update. The diagnostic joins the independently declared internal request digest to the abort and scheduler observations. The scheduler's generated token count stays separate from delivery to the request caller. CPU control receipts describe timeout and pause cancellation with the observed gate state. Device scheduling and recovery evidence come from the runtime owner. [Owned request abort and evidence boundaries](../examples/a800-resume-update/README.md#pause-failure-and-owned-request-abort)

The `resume-update-engine-abort/v1` receipt tracks one engine run. It joins the abort submission to the scheduler terminal record by internal request digest and checks the planned first request after engine resume. This component receipt covers the engine and leaves trainer recovery to the full update receipt. [Native Ascend case and offline replay](../examples/ascend-scheduler-abort/README.md)

The `resume-update-launcher/v1` receipt follows one synchronous Ascend TP1 GRPO launcher. It checks the sealed restore, the published and active BF16 sample, the paired scheduler abort and delivery, and the trajectories and mask count observed by the actual loss. It checks for publications through the last consumed reply, verifies available request weight readbacks and reports their coverage. A second publication connects the updated sample to the first ordinary reply. [Native launcher case and offline replay](../examples/ascend-grpo-launcher/README.md)

The `resume-update-loss-cohort/v1` receipt compares three native synchronous Ascend TP1 GRPO update-2 arms. The worker loss consumed the same four input rows and 128 active tokens in each arm. Before release, the healthy arm records four sampled rank-0 readbacks, the controlled old-weight arm records a stale projection and its restoration, and the missing-readback arm contains three readbacks. The offline replay checks the loss fingerprints and verifies that restoration matched the publisher before request release. [Native loss cohort case](../examples/ascend-grpo-loss-cohort/README.md)

The [TP2 GRPO admission archive](../examples/ascend-grpo-loss-cohort/README.md#tp2-admission-before-native-generation) follows the same checkpoint and four actual loss inputs across healthy and repaired arms. The publisher supplies independent expected shards and both workers report their active projection bytes. The caller owns live admission and holds generation when one rank is stale or its readback is missing. A fresh two-rank match releases the first request and binds its policy and logprobs to the repaired cohort.

`rl-runcheck diagnose --exit-policy ci resume-update examples/ascend-grpo-loss-cohort/tp2-admission.json --case CASE` reads the paired archive offline. `CASE` is required only for this TP2 archive and accepts `healthy`, `stale`, `missing`, or `repaired`. The CI exit codes are 0, 10, 20, and 0 in that order. The normal exit policy returns 0 for verdicts. A malformed archive returns 2. The report identifies update 1 and TP rank 1 in the stale and missing cases. It preserves counts before admission and recommends the next operator action. The experiment covers one controlled restore and one sampled projection.

A [three-update TP2 archive](../examples/ascend-grpo-loss-cohort/README.md#three-consecutive-updates-and-a-delayed-readback)
follows two healthy publications and a controlled replay of rank 1's previous readback
after both ranks loaded the third publication. The caller held the same request before
engine entry with zero generated and zero delivered tokens. Both ranks were read again,
then the same request resumed under the third policy. The offline regression ties the
reply and logprob count to exactly-once consumption of the four current trajectories.
The installed-wheel check records the hash of this fixture alongside the paired archive.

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

Current support includes a full-model and layer-pruned study runner, verl file and event capture, Inferact method archive import, Slurm parent-job replay and a slime/SGLang bridge. msProbe is an optional source of observations. Dedicated UWC export ingestion is planned and requires native test fixtures. In a single-worker Qwen2.5-0.5B BF16 canary on RTX 3090, vLLM 0.33's native CUDA IPC, worker checksums, and generated-token version spans covered the same selected parameter and first requests. An earlier vLLM 0.24 A800 canary exercised the upstream checksum implementation on the older worker. Device-wide coverage, multiple asynchronously updated replicas, native low-precision updates, and diagnosis gains on new natural faults need separate evidence.

Account for resources by parent job and retain unknown values for missing AllocTRES or shared jobs that cannot be apportioned. Token-level comparisons bind snapshot, request, and token position. The one-time `heldout_once` settlement relies on an evaluator-controlled fixed directory. Candidate programs that can access the entire workspace require isolation through a separate account or service. [Long-run resilience simulation](resilience-design.md) · [Evidence contract](evidence-contract.md) · [Pretrained study runner](pretrained-study.md)

## Code boundaries for the first open-source release

The [layer trace workflow](layer-trace.md) follows weight readback when token scores still differ. Its [fixed-token ablation case](../examples/qwen3-fixed-token-ablation/README.md) tests suspected causes through the complete scoring paths and records paired differences and coverage.

**The public interface submits evidence, recomputes results, and selects the next check.** Keep one installable repository and one CLI. The core uses the standard library for device-independent contracts, evaluation, and policy logic. Framework collectors map framework-specific versions, stages, and raw artifacts to common evidence. Each adapter owns its framework dependencies. This allows third parties to verify cases on CPU and contribute a backend independently.

| Order | Current implementation | Minimum change and acceptance criteria |
|---|---|---|
| Unify evidence semantics first | `worker_readback.inspect` checks transport and per-token values, `launch_trace.audit_canary` checks launch stages, and `tool_benchmark.assess` summarizes tool results. | `diagnostic_evidence` already exports launch, text worker, and diffusion receipts as the same v1 record. Original entry points still return their full outputs. Tool scoring and Slurm costs retain existing contracts. |
| Extract common logic when adding the second adapter | A caller-supplied profile pins deployment metadata. `forward_candidate` holds the required observation layout and tolerance for the supported transport protocol. | Reuse core policy code for additional paths and define evidence conversion and matching rules for each protocol. Test compatibility boundaries with version mismatches and negative numerical cases. |
| Separate diagnostic preferences from promotion before wider release | The `forward_loop` SQLite store records experimental comparisons. The opt-in reviewed selector reads a separate operator decision for one immutable round. `heldout_once` depends on an evaluator-controlled directory. | The evaluator retains questions and labels. The operator selects or withdraws a reviewed diagnostic round at the pinned decision path. Expansion to other environments and production activation require separate evaluation and operational approval. |
| Require installability for open-source release | The public preview has an Apache-2.0 license and synthetic cases. CI checks source builds, offline installation, and synthetic replay on Linux with Python 3.10 and 3.12. | CI retains commit-specific acceptance manifests and both distribution packages. Record device support separately for each runtime stack. |

The smallest first-release contribution consists of a minimal receipt with provenance, a runnable reproduction command, and an evidence-based result. Before release, have someone outside development complete that path from the installed wheel and a second contributor integrate a receipt type. If that exposes a need to change training scheduling or evaluation internals, fix the interface before adding backends. Upstream repositories own training engines and low-level fixes. This repository maintains CLI and data field compatibility.

### Checkpoint publication on a co-located actor and rollout

The checkpoint checker compares a CPU-reconstructed checkpoint manifest with each actor, IPC sender and receiver manifest. It then checks the sampled active parameter on both TP ranks, native rejection counters, and the first request after repair. It accepts request-local native execution receipts when a distributed trace is unavailable. [Checkpoint replay and evidence boundaries](../examples/checkpoint-publication/README.md)
