# RL RunCheck

Evidence-based diagnostics for RL training and rollout. [English quickstart](docs/quickstart.md)

The repository is named `rl-runcheck`. The installable package and CLI use `rl-fault-proxy`.

RL RunCheck helps RL engineers identify where a small experiment failed and decide what to retest on the target model and hardware. It reads evidence from training and rollout frameworks and checks versions, numerical results, quality, and accelerator-hours across all attempts at the same task. The core requires Python 3.10 or later.

**The CPU tools support offline replay, fault localization, and resource accounting.** The package ships with two runnable synthetic cases. Existing verl setups can import receipts from actual runs. Hardware and strategy coverage is documented in the [release notes](CHANGELOG.md).

See how training, rollout, small-scale validation, and RSI diagnostics fit together in the [architecture overview](docs/rl-run-overview.svg). For tool coverage and receipt formats, see [compatibility](docs/compatibility.md). For inputs and acceptance criteria at each stage, see the [end-to-end architecture](docs/rl-rsi-end-to-end.md).

## Replay a PPO startup fault on CPU

Run the command below from the source repository root. For a wheel install, follow the [installed quickstart](docs/quickstart.md#run-an-installed-wheel). Both paths work without downloading models, training frameworks, or data.

```bash
export PYTHONPATH="$PWD/src"
python3 -m rl_fault_proxy replay-example critic-backend
```

The synthetic case simulates a request for SDPA that the critic loader overrides with `flash_attention_2`. The `preflight` field shows the actual arguments before and after the fix. The `ppo_steps` field shows the simulated value forward pass and actor and critic updates. The `synthetic_packet_consistent` result means that the fields and accounting reconcile. The 30 accelerator-seconds in the example are synthetic. To use a real archived summary, explicitly pass `--receipt /path/to/summary.json`. To import an original run, see the [replay acceptance guide](docs/replay-acceptance.md).

## Replay a small-to-large comparison on CPU

```sh
python3 -m rl_fault_proxy replay-example small-to-large
```

This synthetic example pairs a 24-layer model with a proxy retaining 8 layers. It simulates a healthy run and a gradient Inf at iteration 4 for each model. The tool recomputes parameter counts, peak device memory, elapsed time, and parent-job resource usage. Reward is constant across all four runs, so the result calls for checking whether the task and reward distinguish the conditions.

Maintainers can run `python3 scripts/validate_cpu.py --package --out artifacts/check-wheel` to verify installation, the CLI, and both synthetic cases from an empty directory. Install Git, `setuptools>=77`, and `wheel` in the validation environment in advance.

## Use prior results to choose the next parity experiment

When weight and scale readback agrees but actor and rollout logprobs differ, hold the weights and trajectory fixed and compare two actor scoring methods. Use the stock scorer as the baseline. Evaluate a candidate that uses the same forward implementation as rollout to help locate the first discrepancy.

Run the following commands from the repository root. Set `stock` to the original worker receipt and `matched` to the candidate receipt from the same comparison. Retain `history` across trials. Set `profile` to the local admission profile that the data owner pinned independently of both receipts. The comparison and queries run on CPU. [Admission profile and comparison criteria](docs/architecture.md#how-diagnostic-policies-carry-forward).

```bash
export PYTHONPATH="$PWD/src"
stock=/path/to/stock-receipt.json
matched=/path/to/matched-receipt.json
profile=/path/to/admission-profile.json
history=artifacts/forward-history
python -m rl_fault_proxy rsi-forward "$stock" --profile "$profile" --state-dir "$history"
python -m rl_fault_proxy.forward_loop "$stock" --profile "$profile" --candidate "$matched" --state-dir "$history"
python -m rl_fault_proxy.forward_loop "$stock" --profile "$profile" --next-recipe --state-dir "$history"
```

The first command checks weights, scales, versions, and token-level readings to choose the next diagnostic step. The second compares the same checkpoint, update, and fixed response and records the decision. The third returns the diagnostic approach to prioritize for the next trajectory in the same environment. A missing profile yields an unsupported result. Establish fresh evidence when changing checkpoints, probes, or the runtime.

For a policy reviewed outside the trial history, use `--reviewed-diagnostic --owner-decision /path/to/current-owner-decision.json` in place of `--next-recipe`. This reads the operator's current decision for an exact evaluated round. Without a matching approval it selects the stock probe when the receipt supports one. [Review and withdrawal contract](docs/architecture.md#reviewed-diagnostic-selection).

### Use a single receipt to decide what to check first

```bash
PYTHONPATH=src python -m rl_fault_proxy.diagnostic_evidence launch spec.json trace.json --job job.json
PYTHONPATH=src python -m rl_fault_proxy.diagnostic_evidence worker /path/to/stock-receipt.json --profile /path/to/admission-profile.json
PYTHONPATH=src python -m rl_fault_proxy.diagnostic_evidence diffusion /path/to/diffusion-lora-receipt.json
PYTHONPATH=src python -m rl_fault_proxy.diagnostic_evidence diffusion-step /path/to/flowgrpo-run
```

All four commands return the same fields. The launch check uses the `check-launch` spec and trace formats. The caller can generate an optional `job.json` from scheduler records. It includes a unique attempt `run_id`, the `config_sha256` matching the spec, the `trace_sha256` of the original trace file, and a lowercase `state` such as `cancelled`. If the scheduler state is omitted, `job_state` is `unknown`. The `worker` check requires a profile that matches the stock receipt. A missing profile yields an unsupported result.

Use `diffusion` to replay one unmerged BF16 LoRA-A slice from a TP=1 worker. It checks the actor's intended bytes, publisher payload, CUDA IPC receiver, active adapter ID, and actual worker readback in order. The input contract and collection points are described in [Diffusion LoRA readback](docs/diffusion-lora-readback.md).

Use `diffusion-step` to replay FlowGRPO step-1 publication from a directory containing `exit-code` and `trace/pid-*.jsonl`. It links the observed optimizer sample to the published BF16 rank-8 LoRA B bytes, checks CUDA IPC receipt and installation, and compares the active GPU projection from a later captured request. The association is based on the recorded process, order, tensor and digest. The [synthetic replay](examples/diffusion-lora-reload/README.md) ships with the source distribution and requires no training library. See the [trace guide](docs/diffusion-lora-readback.md#replay-a-first-flowgrpo-lora-b-step) for evidence limits.

Read `job_state` for job status, `last_verified_stage` for the last stage that passed, and `observed_boundary` to distinguish `missing_evidence` from `failed_check`. All four leave `root_cause: null` pending independent evidence of causality. If the canary passed and the parent job failed, start with the saved artifacts and final acceptance checks. If the first weight swap has no readings, check whether that stage started and finished. The commands are read-only and hash the input files. Run text forward strategy experiments with the `forward_loop` command above. [Modules and data flow](docs/rsi-module-architecture.svg).

## Simulate faults in long-running training

The standalone discrete-event simulator runs without verl, slime, PyTorch, or an NPU. It executes a reference recovery state machine to check fencing of old instances, the durable prefix, candidate group commits, weight acknowledgments, and restoration of training state. The simulator currently operates independently of live framework controllers and model training.

```bash
export PYTHONPATH="$PWD/src"
python -m rl_fault_proxy.resilience list
python -m rl_fault_proxy.resilience run --scenario domain_partition --seed 17 --out artifacts/resilience-domain
python -m rl_fault_proxy.resilience replay artifacts/resilience-domain --out artifacts/resilience-replay
python -m rl_fault_proxy.resilience campaign --seeds 8 --out artifacts/resilience-campaign
```

Each run writes `scenario.json`, the complete `events.jsonl`, `report.json`, `report.md`, `timeline.svg`, and a `manifest.json` with fingerprints for the code and artifacts. Counts and durations come from the simulation, with time measured in virtual ticks. Replay requires matching simulation code and records. It refuses to overwrite an existing directory.

The simulator returns `0` when the simulation passes, `1` for an invariant violation, `2` for an input or artifact error, and `3` for an uncovered case such as a fault that never triggered or an insufficient budget. The evidence import commands retain their own exit codes.

Run these negative controls through the simulator CLI to check its sensitivity.

```bash
# Deliberately remove a safeguard. Expect exit code 1 and the corresponding invariant violation.
python -m rl_fault_proxy.resilience run --scenario stale_completion --unsafe-test disable_fencing --out artifacts/resilience-negative-fencing
python -m rl_fault_proxy.resilience run --scenario weight_interrupt --unsafe-test publish_before_ack --out artifacts/resilience-negative-weight
```

For the implementation and acceptance contract, see the [simulation design](docs/resilience-design.md). For long-running resilience, reference implementations, and framework integration scope, see the [verl/slime adapters](docs/resilience-adapters.md). Run CPU validation with `python scripts/validate_resilience.py --out artifacts/resilience-validation` in an approved remote environment under the project's CPU routing policy.

The [BF16 rollout reload case](examples/bf16-rollout-reload/README.md) reproduces a stale publication on a live vLLM worker and replays its receipt on CPU.

## Quick start

Run these commands from the repository root with Python ≥ 3.10 and the standard library.

```bash
export PYTHONPATH="$PWD/src"
python -m rl_fault_proxy plan examples/mock-healthy.json --out artifacts/plan-001
python -m rl_fault_proxy run examples/mock-healthy.json --out artifacts/healthy-001
python -m rl_fault_proxy run examples/mock-late-failure.json --scenario late_failure --out artifacts/fault-001
```

Expect the final command to return `1`, print `anomaly (synthetic)`, and record `anomaly` in the report. The example simulates a late metric crossing its limit without running training. Use a fresh output directory each time. The tool refuses to overwrite existing results.

```bash
python -m rl_fault_proxy assess examples/mock-healthy.json artifacts/healthy-001/evidence.json --out artifacts/recheck-001
python -m unittest discover -s tests -v
```

The native probe importer includes a reproducible synthetic example.

```bash
python -m rl_fault_proxy.demo_probe artifacts/native-demo
python -m rl_fault_proxy import-probe artifacts/native-demo/manifest.json \
  artifacts/native-demo/probe-run --spec artifacts/native-demo/import-spec.json \
  --out artifacts/native-import
python -m rl_fault_proxy verify-import artifacts/native-import \
  --source-run-dir artifacts/native-demo/probe-run
```

Expect **3 F checks to pass and 1 L check to be uncovered**, with an overall result of uncovered. `verify-import` establishes consistency and reproducibility for the selected artifacts. [Native probe import](docs/native-probe-import.md).

The following commands replay an online event example.

```bash
python -m rl_fault_proxy.demo_events artifacts/events-late --scenario late_nonfinite
python -m rl_fault_proxy import-events artifacts/events-late/manifest.json \
  artifacts/events-late/events.jsonl --out artifacts/events-late-import
python -m rl_fault_proxy verify-events artifacts/events-late-import \
  --source-trace artifacts/events-late/events.jsonl
```

Expect `import-events` to return 1. In the synthetic events, reward rises and an attempt after 300 successful updates contains a non-finite value. The importer should flag the anomaly. For the protocol, recorder, and framework integration scope, see [online events](docs/online-events.md).

The verl training path on Ascend uses the existing `file` logging backend as its first choice. The following commands show how to import its logs.

```bash
python -m rl_fault_proxy.demo_verl artifacts/verl-late --scenario late_gradient
python -m rl_fault_proxy import-verl artifacts/verl-late/manifest.json \
  artifacts/verl-late/metrics.jsonl --spec artifacts/verl-late/verl-spec.json \
  --out artifacts/verl-late-import
python -m rl_fault_proxy verify-verl artifacts/verl-late-import \
  --source-log artifacts/verl-late/metrics.jsonl
```

Expect `import-verl` to return 1. In the synthetic log, reward rises while the gradient exceeds its bound in record 301. File logs support aggregate scalar checks and omit successful update counts and rank or weight synchronization receipts. For setup, the verified upstream commit, and handling of null values and gaps, see [verl log import](docs/verl-file-import.md).

In your development environment, run `python -m pip install -e .` to use the `rl-fault-proxy` command directly. Editable installation requires setuptools. The core and unittest use the standard library. Workflows that require CANN, torch_npu, verl, or model weights use a separately provisioned environment.

## Current capabilities

| Module | Current implementation |
|---|---|
| Configuration contract | Model and candidate identities, update scope, transformation recipes, evaluation identity, check thresholds, actual exposure |
| Validation plan | Selects F/R/S/L per fault condition without requiring all four types to run in sequence |
| Checker | Condition and capability coverage, state mapping, missing evidence, scalar bounds, and run identity binding |
| Simulation backend | Two deterministic synthetic scenarios covering healthy behavior and a late anomaly |
| External evidence import | Imports collected observations under a shared JSON contract. Input must conform to the contract |
| Native probe adapter | Independently recomputes response logprobs from supported probe JSON and checks ranks, tokens and masks, reference data, and rollout weight versions |
| verl log adapter | Binds metrics explicitly to the file backend, preserves nulls and valid prefixes, and detects gaps in training logs. Its scope is aggregate log evidence |
| Online event checks | Freezes expected ranks and execution identity, correlates rollout, reward, update, and synchronization events, and computes exposure over the observation window |
| Event recorder | Synchronous JSONL recorder owned by one PID and thread. Creates a new file exclusively, seals it explicitly, and stops on failure |
| Optional tensor observations | Counts non-finite and missing values before PyTorch serialization for tensors selected by the caller |
| Artifact verification | Preserves input byte fingerprints, repeats the import, and compares evidence, plans, reports, and Markdown |
| Outputs | Configuration snapshots, plans, evidence, and JSON and Markdown reports |

Expert pruning, layer pruning, quantization, LoRA, SFT, and distillation are currently **declarative recipes**. Implementations that transform models will interpret their parameter dictionaries. The core runs independently of training frameworks, msProbe, search tools, and agents. The verl file adapter reads logs offline.

## Validation semantics

| Type | Question | Execution requirements |
|---|---|---|
| F | Do the forward pass, backward pass, or update pass checks for fixed inputs, trajectories, or state? | Fixed, comparable state and a valid oracle |
| R | Do resources, topology, communication, or lifecycle events trigger the fault? | Relevant resource pressure and lifecycle events |
| S | Does the short online loop from rollout through reward to update run correctly? | A real online loop with known weight-version relationships |
| L | Does the fault emerge as policy or optimizer state accumulates? | Real online history and enough actual exposure |

These categories describe validation tasks. Actual training requires a separate training backend. Use fixed trajectories for faults they can exercise, and use online runs for faults that require online history.

Checks can return four results. `anomaly` means a bound was exceeded under applicable conditions. `unknown` means evidence was insufficient, state mapping was invalid, or the check was skipped. `uncovered` means the condition was inactive, the required capability was absent, or exposure was insufficient. `pass` means the check passed within its declared scope. The checks require evidence of stability beyond rising reward.

Assessment and import commands return `0` when planning succeeds or assessment completes with no detected anomaly. **The result can still be unknown or uncovered.** They return `1` for an anomaly and `2` for configuration, evidence format, or I/O errors. Automated gates must read `report.json.overall`. For `run-hf-trial` and `run-study`, `0` means the specified experiment and evidence checks completed. Read the trial or study report for the results, including expected anomalies from injected faults.

## Repository layout

```text
src/rl_fault_proxy/
  contracts.py       JSON contracts and configuration fingerprints
  planner.py         Maps fault conditions to validation plans
  checks.py          Evaluates evidence under applicable conditions
  report.py          JSON and Markdown reports
  cli.py             plan / run / assess, three import paths, and verification commands
  native_probe.py    Native probe JSON observation adapter
  verification.py    Verification of original inputs and output artifacts
  demo_probe.py      Synthetic producer artifact generator
  event_contracts.py Synchronous online event protocol and plan binding
  event_writer.py    Single-owner event recorder
  online_events.py   Online event analysis and exposure counts
  demo_events.py     Synthetic healthy, late-anomaly, and older-version events
  verl_metrics.py    Aggregate scalar import for the verl file backend
  demo_verl.py       Synthetic healthy, late-gradient-anomaly, null, and corrupt-tail logs
  backends/          Backend protocol and mock implementation
examples/            Synthetic example configurations
tests/               Contract, negative case, and CLI regression tests
scripts/             Reproducible CPU validation and optional offline packaging checks
docs/                Architecture, evidence protocol, integration roadmap, and related work
```

Start with the [architecture](docs/architecture.md), [evidence protocol](docs/evidence-contract.md), and [integration roadmap](docs/integration.md). For design references and what the project reuses, see [related work](docs/related-work.md). For live integration, complete one working training path first to avoid maintaining several training engines at once.

For training-side collection and the small standalone PyTorch loop that exercises the interfaces outside verl, see [tensor observations](docs/torch-observations.md). Acceptance on the target framework and A5 still requires real device evidence.

Generate the collection patch for a pinned official verl revision with `prepare-verl-patch`. The tool leaves the target source untouched so you can apply the patch after confirming it fits your setup. This integration records local gradients. Successful updates and synchronization require their own evidence. [verl FSDP worker capture patch](docs/verl-worker-capture.md).

Run full CPU validation with `python3 scripts/validate_cpu.py --out artifacts/check-001`. In an isolated environment with setuptools and wheel installed, add `--package` to check the source distribution's documentation and example links, build a wheel from the source distribution, and replay the examples after an isolated installation.

The short RL study runner compares a pretrained model and a layer-pruned proxy in healthy and injected-fault conditions. It records model identities, events, checkpoints, and cost observations. [Pretrained model study](docs/pretrained-study.md).

## Smaller public candidates from the same model family

With the package installed, run `python -m rl_fault_proxy.community_models --target Qwen/Qwen3.5-397B-A17B --search Qwen3.5`. You can also pass `--candidate ORG/MODEL` more than once. The command prints JSON and exits with code 2 for candidate errors. It fetches only Hugging Face model metadata and `config.json` at a pinned 40-character SHA. If the official endpoint is unavailable, use `--hub https://hf-mirror.com`. The command accepts only that mirror and the default `https://huggingface.co`, and records the endpoint in its JSON output. For offline use, pass `--snapshot-dir DIR` and supply a self-contained snapshot with `DIR/ORG/MODEL/model_info.json` containing the raw Hugging Face `/api/models/ORG/MODEL` JSON, including `id`, `sha`, `siblings`, and optional `safetensors.total`. Place the original `config.json` for that SHA in the same directory. The tool relies on the snapshot creator to supply the config matching that SHA. The `recipe_leads` for three exact Qwen3.5 IDs come from the official verl Megatron NPU GRPO guide. Unknown models return an empty list, and the index covers a subset of available recipes. Recommendations cover configuration-level preflight or replay under target conditions. Actual precision, quantization, hardware behavior, and training behavior require empirical validation.

## Paired accuracy on the same questions

Compare the baseline and candidate checkpoints question by question using the same task and sampling protocol.

```shell
PYTHONPATH=src python -m rl_fault_proxy.paired_quality protocol.json baseline.json candidate.json
```

The protocol specifies the question list, number of answers per question, scorer, sampling procedure, allowable accuracy drop, and confidence level. Both run records bind to the protocol and provide a 0/1 correctness label for every answer to each question. The [minimal runnable example](tests/test_paired_quality.py) shows the format. Use `--expected-protocol-sha256` to check an externally supplied protocol digest. The tool uses the question as the statistical unit and reports correct answers and total answers for both sides, along with the accuracy difference. Diagnostic sets get descriptive results only. Statistical inference on the held-out set depends on question independence, scoring, and sampling records. Formal promotion also requires review of the preregistered protocol, real device execution, independent held-out data, and total cost.

### Inspect transport and numerical parity in a worker receipt

With the package installed, run `python -m rl_fault_proxy.worker_readback /path/to/worker-receipt.json`. This offline readback checker reports two results. Use `status` and `earliest_boundary` to check agreement between the sender's encoding, the worker's resident weights and scales, and the effective BF16 weights before and after scoring. Then read `numeric_parity_status`, which compares actor and rollout logprobs token by token for the same prefix. It counts fixed responses and generated responses separately and uses an absolute error threshold of 0.001.

The receipt records an initial load, a reload of the same weights, and an update. If it also records a restoration and reinstall via IPC, the checker validates the restoration readings, the worker identity at reload, the payload, and the loaded weights before the final install. The process exit code reports command completion. Automated checks should read the separate weight-swap and numerical results in the JSON.

### Check MXFP4 values and scales after a weight swap

Export the same logical shard from sender and receiver. Convert the device layouts to one E8M0 scale per 32 E2M1 values, with even positions in the low nibble. The commands below compare the same synthetic block, then change its scale. The second comparison should exit with code 1 and report changes to 1 scale and 32 decoded values, with unchanged value encodings. Real worker receipts must also bind the loaded policy version and the version used on first consumption. [Synthetic example](examples/mxfp4-synthetic.json).

```sh
example=examples/mxfp4-synthetic.json
PYTHONPATH=src python3 -m rl_fault_proxy.mxfp4_blocks "$example" "$example"
changed=$(mktemp)
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); d["blocks"][0]["scale_hex"]="79"; print(json.dumps(d))' "$example" > "$changed"
PYTHONPATH=src python3 -m rl_fault_proxy.mxfp4_blocks "$example" "$changed"
```

When online, the model finder also checks the shard file listing against the safetensors tensor index at the pinned revision. An older offline snapshot with only conventional numbered shard filenames returns `file_listing_only`. Zero-based numbering requires the index. Both results describe metadata only.

## Locate changes after a component upgrade

Capture one snapshot from the old environment and one from the new environment. Use a local checkout with the original tags to compare the same Python entry points and dependency files without loading the target model. Run the commands below from this repository's root and set `checkout` to the absolute path of a vllm-ascend repository containing both tags.

```sh
checkout=/path/to/vllm-ascend
for tag in v0.23.0 v0.30.0; do
  jq --arg repo "$checkout" --arg ref "refs/tags/$tag" \
    '.components[0].git_checkout=$repo | .components[0].git_ref=$ref' \
    examples/migration-vllm-ascend.json > "/tmp/rl-as-$tag-spec.json"
  PYTHONPATH=src python3 -m rl_fault_proxy.migration capture "/tmp/rl-as-$tag-spec.json" > "/tmp/rl-as-$tag.json"
done
PYTHONPATH=src python3 -m rl_fault_proxy.migration diff /tmp/rl-as-v0.23.0.json /tmp/rl-as-v0.30.0.json
```

This example selects three weight synchronization methods. For an actual model, specify the model revision, the SHA256 digests of the model config and tokenizer, and the actual training recipe's SHA256 digest. For each component, identify its role in training, rollout, runtime, or weight synchronization, and specify the source checkout and entry points used. Add `distribution` to capture installed versions from the interpreter in each environment. The `dependency_files` read from the tag describe the dependencies declared by that version. Results report both sources separately. Callers derive the environment ABI fingerprint from verified records such as the image, drivers, and CANN version.

The results list changes in selected method signatures, implementations, and directly pinned dependencies. They identify the earliest observed change and list evidence still needed. For a weight-swap difference, use the same weights and request to verify receiver values, scales, versions, and the first request after the swap. When model families differ, establish a baseline for each model in its known environment before comparing behavior across the migration.

## Use real experiments to choose the next run

Replace `/path/to/study-bundle` with the directory containing your experiment artifacts. The first command recomputes the elapsed time, evidence coverage, and next-step recommendation. A single-accelerator HF trial measures time from trial start and records the first alert when the gradient check blocks an update. Artifacts without that timestamp have unknown alert timing.

```sh
PYTHONPATH=src python3 -m rl_fault_proxy verify-study /path/to/study-bundle --benchmark
PYTHONPATH=src python3 -m rl_fault_proxy.tool_benchmark suite.json baseline.json candidate.json
PYTHONPATH=src python3 -m rl_fault_proxy next-experiment suite.json baseline.json candidate.json --workload-manifest workload.json
```

Use the last two commands for your own controlled comparisons. Freeze the workload manifest (task, fault injection, recipe, and input identities), independent held-out cases, and thresholds before running either approach. Record elapsed time, accelerator-hours, detection results, and first detection time across every attempt for each approach. The fault localization track also requires the first point of divergence. Save the workload manifest digest read by each run. The decision command rereads the manifest, computes its SHA256 digest, and checks it against the suite and both run records. Provide original scheduler records and device logs for an independent audit. [Scoring inputs and edge cases](tests/test_tool_benchmark.py).

The scorer compares missed detections, false positives, localization accuracy, time to first detection, and total cost. Keep the baseline if quality regresses and collect more evidence if the comparison is inconclusive. Retest on the target model and device after the candidate passes. Use the paired accuracy check above to evaluate model task quality. A research agent can save the `next-experiment` JSON as input for the next round. An independent evaluator retains the detailed answers and run records.

### From the candidate model to the target RL task

The [RL lifecycle metrics](docs/rl-lifecycle-metrics.md) list what to measure at each stage, with units, denominators, and tools. To compare two approaches, fix the task and acceptance conditions, then account for elapsed time and accelerator-hours across all attempts until the result is usable. Launch checks cover the first update and weight swap. Restoring from a checkpoint and delivering the final model have separate acceptance criteria.

The [architecture and responsibilities](docs/architecture.md) describe the handoffs among the development set, training framework, independent evaluator, and target hardware. Run the following commands from the repository root. Interpret the results using the JSON status, decision, and evidence scope.

~~~bash
export PYTHONPATH=src
python3 -m rl_fault_proxy plan-layout examples/rl-layout.json
python3 -m rl_fault_proxy check-launch canary-spec.json adapter-events.json
python3 -m rl_fault_proxy check-operator examples/operator-gate.json
python3 -m rl_fault_proxy import-parity inferact-canary.json scorer-replay.json
python3 -m rl_fault_proxy compare-performance comparison.json
python3 -m rl_fault_proxy select-probes dev.json > frozen-fit.json
python3 -m rl_fault_proxy.heldout_once init evaluator-task --workload workload.json --development dev.json --fit frozen-fit.json --heldout heldout.json
python3 -m rl_fault_proxy.heldout_once evaluate evaluator-task
python3 -m rl_fault_proxy allocation-cost accounting.psv 1001 1002
python3 -m rl_fault_proxy next-experiment suite.json baseline.json candidate.json --workload-manifest workload.json --sacct accounting.psv --attempt-map attempts.json
python3 -m rl_fault_proxy.upstreams examples/rl-upstreams.json
~~~

Pass `--audit-source /path/to/audit.py` to compare a local source file with an unambiguous audit digest in the caller-supplied archive manifest.

Evaluators can run evaluate-probes repeatedly for offline debugging. Formal one-time scoring uses a heldout_once directory controlled by the independent evaluator. Keep the Slurm export header and the JobID, State, ElapsedRaw, AllocTRES, Comment, Start, and End columns. Set run_id in Comment at submission and export records for all attempts. Include schema_version (set to 1), resource, and the run_id and exclusive job_ids for each of baseline and candidate in attempts.json. If the scheduler records and declarations fail to reconcile, collect more evidence or retain the baseline.

### Advance from held-out evaluation to target hardware

The independent evaluator preregisters the target evaluation by passing `--target-scope target-scope.json` to `heldout_once init`. The JSON requires the fields below.

| Field | Value |
|---|---|
| `schema_version`, `task_id` | Set the schema version to 1 and use the same task ID for development, held-out evaluation, and target evaluation |
| `suite_sha256`, `workload_sha256` | Use `tool_benchmark.suite_sha256` and the SHA-256 of the original target workload file, respectively |
| `model_id`, `parameter_count`, `hardware` | Freeze the target model and parameter count. Match the hardware fields in the target benchmark, including accelerator type, accelerator-hour unit, and device count |
| `baseline_strategy_sha256`, `candidate_implementation_sha256` | Identify the actual baseline strategy and candidate implementation versions, respectively |

After running `evaluate` and receiving `passed_heldout`, register the results from both sides on the target hardware. Both run records must include `strategy_sha256`. Use the registered strategy digest for the baseline. For the candidate, use `contracts.canonical_hash({"fit_sha256": canonical_hash(frozen_fit), "implementation_sha256": candidate_implementation_sha256})` to bind the probe set that passed held-out evaluation to the candidate implementation.

```sh
python -m rl_fault_proxy.heldout_once evaluate-target evaluator-task \
  --suite target-suite.json --baseline target-baseline.json --candidate target-candidate.json \
  --workload target-workload.json --accounting target-sacct.psv --attempt-map target-attempts.json
```

Target evaluation recomputes paired quality and cost and reconciles all parent jobs. Actual allocations for failed and canceled attempts and retries count toward both accelerator-hours and cumulative scheduler job-seconds. A passing candidate must account for all attempts, stay within the cumulative time budget, and use at most the baseline's cumulative job time. The public result contains only the decision and summary. Target evaluation can run once per directory, and invalid input consumes that evaluation. The candidate reads only the public result provided by the evaluator. The responsible owner submits jobs and approves activation. The evaluator audits actual execution, sample independence, and hardware provenance.
