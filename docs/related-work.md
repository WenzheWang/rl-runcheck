# Related work and reuse boundaries

RunCheck uses a standard-library core to diagnose saved RL training and rollout receipts. Choose the upstream tool that owns the measurement, then keep the original observation and its scope with the diagnosis. Pin the source revision and verify its license before adapting an exporter.

| Investigation | Tool and handoff |
| --- | --- |
| Find silent failures during training | [TrainCheck](https://www.usenix.org/conference/osdi25/presentation/jiang) infers and checks training invariants. Its paper reports detection on 18 of 20 reproduced training errors. That result applies to its own evaluation set. |
| Read active worker parameters after an update | [vLLM Weight Checker](https://docs.vllm.ai/en/stable/training/weight_updates/weight_checker/) can provide the worker checksum. RunCheck checks it against the recorded actor intent, sent payload, and request observations. |
| Compare stage-specific weights on Ascend | [msProbe UWC](https://mindstudio-docs-master.readthedocs.io/zh-cn/latest/msprobe/docs/zh/user_guide/rl_weight_consistency_verify/) owns its collection and precision checks. Verify the sampled weights and their coverage before passing a receipt to a downstream audit. |
| Investigate a historical step-time regression | [RL-Insight offline degradation analysis](https://github.com/verl-project/rl-insight/pull/168) locates time ranges and associated monitoring signals from a local Prometheus TSDB. Use run and step identity to correlate those signals with saved worker and scheduler receipts. |

The published RunCheck [cases](cases.md) demonstrate specific failure boundaries. A comparative detection rate or reduction in retry card-hours needs the same independent cases and resource budget across the tools being compared.

| Project | What to reuse or learn from | Current integration |
|---|---|---|
| [verl-ascend-recipe / small_for_large](https://github.com/verl-project/verl-ascend-recipe/tree/main/small_for_large) | Expert statistics and pruning as a baseline for building a proxy | Design reference. Pruning alone does not establish RL fault fidelity. |
| [msProbe](https://github.com/Ascend/msprobe) | Precision observations, anomaly localization and comparison | The integration boundary converts its measurements to evidence. msProbe is optional. |
| [Inferact Zero-Mismatch RL](https://github.com/vllm-project/zero-mismatch-rl/tree/23659c1857ea8d15952d4b1397a8835f42833b6f) | Choose a fixed-input isolation workflow, compare native scores, and validate a suspect backward with matched operands and independent controls. | `import-parity` reads a local canary and scorer receipt. The acquisition scripts are selected by the caller. The [parity workflow](workflows.md#reuse-fixed-rollout-parity-evidence) describes the supported handoff. |
| [verl checkpoint](https://verl.readthedocs.io/en/latest/advance/checkpoint.html) | Ownership and restoration of model, optimizer and extra state | No recovery adapter. Driver callbacks do not replace rank-local capture. |
| [verl FileLogger](https://github.com/verl-project/verl/blob/dc709afb7a74fd2645640a4e5f2fdf40166b4fbb/verl/utils/tracking.py#L529) | Aggregate scalar JSONL from the file backend | Independent import and verification. See the [file contract](verl-file-import.md) for rank and synchronization limits. |
| [Hypothesis stateful testing](https://hypothesis.readthedocs.io/en/latest/stateful.html) | Generate and shrink valid state-machine traces | Optional future integration. |
| [Optuna multi-objective](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/002_multi_objective.html) | Record candidate objectives and constraints | Optional future integration. Avoid pruning late-failure trials based only on early reward. |
| [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) | Program search and strategy versioning | Design reference. Freeze the checker before evaluating search. |

Reuse training frameworks and diagnosis tools. Keep candidate selection, activation coverage, fault fidelity and reporting in this repository. Contribute general operator, communication and checkpoint fixes to their owners, and keep a reproducible test here.

These references identify integration boundaries. They establish neither cross-model generality nor novelty claims.

## Design lessons from RSI repositories

| Project | Mechanism | Application here |
|---|---|---|
| [Karpathy autoresearch](https://github.com/karpathy/autoresearch/blob/master/program.md) | Fixed budget and evaluator, restricted files, recorded successes and failures | Freeze diagnostics, evaluation and budget before varying candidates. Compare cost after quality passes. |
| [Meta-Harness](https://github.com/stanford-iris-lab/meta-harness) | Separate the harness under improvement, search entry and tasks | Separate the RL adapter from experimental choices. Use the same evidence format when adding a backend. |
| [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) | Track candidate programs, scores, archives and subsequent choices | Record immutable candidate identities, reasons and failures. Prevent incorrect inheritance and redundant trials before broadening search. |
| [AI Scientist v3](https://github.com/SakanaAI/AI-Scientist-v3/blob/main/docs/usage.md) | Hold out final evaluation and preserve incomplete or invalid evidence | Independently assess new faults and decide which scopes the diagnostic strategy may cover. |
| [InferRSI](https://github.com/InferMatrixLab/InferRSI) | Separate inference optimization from the evaluation of reusable knowledge | Test a frozen diagnostic policy with knowledge enabled and disabled. Keep failed and inconclusive cases in the denominator. |
| [HyperInfraRSI](https://arxiv.org/abs/2612.05885) | Version the procedures and executable checks used for later distributed-training trials | Version RunCheck's decisions and case evidence independently. Replay the same bring-up cases before changing the decision policy. |
| [RSInfer](https://arxiv.org/abs/2612.05815) | Track serving state across a change and verify behavior after cold start | Verify a fresh request and restart separately from a successful in-place weight update. |

## Operator and engine baselines

### Readouts to reuse

| Upstream | What to import into RunCheck |
| --- | --- |
| [MindStudio msProbe UWC](https://mindstudio-docs-master.readthedocs.io/zh-cn/latest/msprobe/docs/zh/user_guide/rl_weight_consistency_verify/) | Reuse staged weight comparisons and load observations. Record the observed shard and coverage. Compare active weights on fresh requests and across refreshes when investigating late buffer reuse. |
| [NVIDIA Dynamo 1.7.1](https://docs.nvidia.com/dynamo/v1.7.1/reinforcement-learning/rollout-weight-updates#validate-the-complete-update) | Use the selected-worker inventory, target version, refresh and first-request evidence. Correlate the trace with worker tensor receipts where version labels alone are insufficient. |
| [verl RL-Insight 0.4.0](https://github.com/verl-project/rl-insight/releases/tag/v0.4.0) and [NeMo RL spans](https://docs.nvidia.com/nemo/rl/latest/observability/span-groups.html) | Reuse run identity, phase timestamps and rollout policy versions. Preserve their source and clock scope when pairing with a separate worker or scheduler receipt. |
| [Ascend msprof-analyze](https://gitcode.com/Ascend/msprof-analyze) and [MindStudio Insight](https://msinsight.readthedocs.io/zh-cn/26.1.0/zh/user_guide/system_tuning.html) | Use operator, collective and RL phase profiling to choose a probe. Test a performance claim with matched complete updates and their actual workloads. |
| [Microsoft Post-Training Toolkit](https://github.com/microsoft/post-training-toolkit) and [AutoRL](https://arxiv.org/html/2611.17790v1) | Compare alerts or recipe-repair decisions against a fixed troubleshooting procedure on shared held-out cases. Score intervention quality, time and allocation cost separately. |

These are upstream interfaces or experimental baselines. A RunCheck adapter needs a pinned export, a representative clean and faulty pair, and a replay test with the intended runtime identity.

| Project | What to use in an evaluation | Evidence boundary |
|---|---|---|
| [RL-Kernel v0.1.1](https://github.com/RL-Align/RL-Kernel/releases/tag/v0.1.1) with [vime](https://github.com/vllm-project/vime) | Hold the model, token IDs, and weight version fixed. Compare native execution with the selected kernel and record dispatch, fallback, operator accuracy, and complete update latency. | Qwen3-8B BF16 is a published vime/vLLM/Megatron reference. The [pinned 200-update archive replays](rl-kernel-acceptance.md) report separate H100 and MI300X results and disclose which performance comparisons the recorded conditions support. Target Ascend and MoE routes need their own evidence. |
| [VeXact](https://github.com/verl-project/vexact) | Use its shared training and generation path as a reference for matched token probabilities. Record the actual model, engine, device and parallel layout with the result. | Replacing the generation path can change memory and throughput. Keep it separate from a RunCheck diagnosis or an exact kernel replacement. |
| [Unimatch](https://arxiv.org/abs/2611.37869) and [NeMo RL Router Replay](https://github.com/NVIDIA-NeMo/RL/releases) | Use differing train/inference layouts and preserved expert routing as separate test dimensions. Preserve the original global token/weight identities. | Different layouts, routed experts, and bitwise agreement are separate claims. Prefer direct target receipts for each. |

## Integration priorities

Use the external framework that owns the measurement. RunCheck should bind its receipt to a candidate, compare it with a control, and decide which diagnostic evidence is still missing.

| Priority | Upstream capability | RunCheck integration boundary |
| --- | --- | --- |
| 1. Score a frozen rollout | [Inferact isolation workflow](https://github.com/vllm-project/zero-mismatch-rl/blob/23659c1857ea8d15952d4b1397a8835f42833b6f/skill/guides/debugging-mismatch/01-isolate-the-side.md) and [native vLLM trace replay](https://github.com/vllm-project/vllm/pull/46701) | Start with archived active weights, policy version, fixed tokens, and native scores. Reuse a supported recipe or existing capture before writing a probe. Verify the first differing token with the [fixed BF16 trajectory example](../examples/qwen3-fixed-token-ablation/README.md) when its runtime matches. |
| 2. Capture a failure before restart | [verl RL-Insight](https://github.com/verl-project/rl-insight/releases/tag/v0.4.0), [msProbe UWC](https://mindstudio-docs-master.readthedocs.io/zh-cn/latest/msprobe/docs/zh/user_guide/rl_weight_consistency_verify/), and the existing vLLM receipt | Add a small adapter that binds run and update identity, policy version, rank coverage, and a path to the original evidence. First verify a healthy and a failed or stale update. Lifecycle spans indicate when and where to inspect. Worker readbacks establish what loaded. |
| 3. Evaluate a performance change | [RL-Kernel](https://github.com/RL-Align/RL-Kernel/releases/tag/v0.1.1), [vime](https://github.com/vllm-project/vime), and [msprof-analyze](https://gitcode.com/Ascend/msprof-analyze) | Import dispatch, fallback, and hotspot observations. Compare candidate and stock with the same valid tokens, target layout, and complete update window. Require numerical and reward checks before accepting a performance claim. |
| 4. Test diagnosis reuse | [HyperInfraRSI](https://arxiv.org/abs/2612.05885), [InferRSI](https://github.com/InferMatrixLab/InferRSI), and [Meta-Harness](https://github.com/stanford-iris-lab/meta-harness) | Compare a frozen inherited policy with the same diagnostic path without prior results. Count inconclusive, wrong and failed attempts, first correct localization time, and total allocation. Keep proposal and scheduling engines external until a held-out comparison establishes the value of inheritance. |

Build the next target-side adapter around a real failure with an independent healthy or repaired control. Example receipts for empty EP rank, long-context CP/TP, and BF16 reload remain scenario-specific. A new precision, topology, or framework version requires its own target evidence.
