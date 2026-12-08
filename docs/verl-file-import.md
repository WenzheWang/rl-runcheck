# File log import for verl and Ascend training

This repository reads JSONL from verl's existing `file` backend and produces common evidence, fault reports, and reproducible artifacts. The core runs outside training without importing verl, Ray, torch, or torch_npu. The current implementation is an **aggregate metrics importer**. A5 runtime compatibility and in-rank online event capture still require validation in the target environment.

## Source reviewed

The format was checked on 2026-10-23 against upstream [verl](https://github.com/verl-project/verl) commit `dc709afb7a74fd2645640a4e5f2fdf40166b4fbb`. Check the version actually deployed against this reference.

| Source | Verified behavior | File SHA256 |
|---|---|---|
| [tracking.py](https://github.com/verl-project/verl/blob/dc709afb7a74fd2645640a4e5f2fdf40166b4fbb/verl/utils/tracking.py#L529) | Built-in file backend, output path environment variable, and step/data JSONL | `b237109346c1133ecbdd615e5631e49021609eaeb59f100629e894bfd32ca3c1` |
| [ray_trainer.py](https://github.com/verl-project/verl/blob/dc709afb7a74fd2645640a4e5f2fdf40166b4fbb/verl/trainer/ppo/ray_trainer.py#L1767) | Records training/global_step. Critic warmup can skip actor updates. | `eb41f99ccc66976eab14ebe35aa1aa5b7318e02469240ef1569ac4c884c94312` |
| [v1/trainer_base.py](https://github.com/verl-project/verl/blob/dc709afb7a74fd2645640a4e5f2fdf40166b4fbb/verl/trainer/ppo/v1/trainer_base.py#L515) | Uses shared Tracking and logs after aggregating training metrics | `293af89dab738cc57a67a8cc730f3337622685e29d96dfdd2e9af1e6fc2144e8` |
| [metric_utils.py](https://github.com/verl-project/verl/blob/dc709afb7a74fd2645640a4e5f2fdf40166b4fbb/verl/trainer/ppo/metric_utils.py) | Defines critic/rewards/mean and other metrics | `d857834a6593301ad932ce2fd2e41e781ee140d0f1dafcfe157b97a0625e847f` |

`verl-ascend` is the collector's deployment label in the import spec. Verification of a separate repository or other versions remains outside this format check. The target Ascend branch must retain the file format and `training/global_step` field. Other formats require a new adapter. Remote source inspection and execution of unfamiliar branches are outside the importer's scope.

## Enable logging in an existing training task

In a working verl task, add `file` to `trainer.logger` alongside any other required backends, for example `['console','file']`. Set `VERL_FILE_LOGGER_PATH` in the driver environment to an unused file path with an existing parent directory. For Ray submissions, pass it to the actual trainer process using the existing job configuration. Ray runtime_env and the training launcher are managed by the caller.

The reference FileLogger opens the path with `wb`. Use **a new log file for every run or resumption** and a single writer per file. Import a stable snapshot after training has stopped or completed. The importer compares file state before and after reading. It expects a file with no concurrent writes.

A typical record looks like this.

```json
{"step":301,"data":{"training/global_step":301,"actor/grad_norm":1.2,"critic/rewards/mean":0.8}}
```

Only records containing `training/global_step` enter the training metric series. The receipt counts validation-only records as ignored. Training steps must increase consecutively from the spec's `first_train_step` and match in the inner and outer fields. For a resumed run starting at 301, specify 301. The preceding 300 steps are outside the observation window.

## Runnable example

Run from the repository root.

```bash
export PYTHONPATH="$PWD/src"
python -m rl_fault_proxy.demo_verl artifacts/verl-late --scenario late_gradient
python -m rl_fault_proxy import-verl artifacts/verl-late/manifest.json \
  artifacts/verl-late/metrics.jsonl --spec artifacts/verl-late/verl-spec.json \
  --out artifacts/verl-late-import
python -m rl_fault_proxy verify-verl artifacts/verl-late-import \
  --source-log artifacts/verl-late/metrics.jsonl
```

The import command is expected to return 1. Among 301 **synthetic training log records**, reward continues increasing while the gradient norm crosses the configured threshold on record 301. An additional validation record brings the total to 302. The example uses synthetic logs without training, optimizer updates, or A5 execution. Its all-zero producer revision is a placeholder.

| Scenario | Aggregate metric result | Overall result |
|---|---|---|
| healthy | Configured scalar checks pass | uncovered because online closed-loop, full optimizer, and update exposure evidence is missing |
| late_gradient | Gradient exceeds the threshold while reward rises | anomaly |
| null_gradient | The gradient is null, so its value and health are unknown | unknown |
| damaged_suffix | JSON at the end is incomplete. The importer retains the prefix and reports unknown metrics before considering the update budget. | unknown |

## Fixed import contract

`verl-spec.json` accepts exactly the fields shown below.

```json
{
  "schema_version": 1,
  "format": "verl-file/v1",
  "manifest_sha256": "<64 hexadecimal characters from canonical_hash(manifest)>",
  "origin": "imported",
  "mode": "L",
  "mapping_valid": true,
  "producer": {"framework": "verl-ascend", "revision": "<actual 40-character deployed commit>"},
  "first_train_step": 301,
  "metrics": {"grad_norm": "actor/grad_norm", "reward_mean": "critic/rewards/mean"}
}
```

Replace the angle-bracketed placeholders before running. Compute `manifest_sha256` with this repository's `canonical_hash`, which hashes the canonical manifest representation. `metrics` explicitly maps output metric names to source fields and accepts 1–64 entries. Output names begin with a lowercase letter, use lowercase letters, digits, and underscores, and contain at most 64 characters. Reserved metrics are `source_prefix_valid`, `logged_train_records`, and `logged_step_span`.

For each log case, use `requires_conditions=["verl_file_metrics"]` and `requires_capabilities=["aggregate_scalar_metrics"]`, and choose S/L according to the target. The declared mode is separate from evidence of online RL execution. For scalar checks, also require `source_prefix_valid >= 1`. Record count and step span describe the input window only. Logs omit termination status, so a valid prefix and a successfully completed run require separate evidence.

Missing fields and null values remain null. A gap, duplicate step, format error, or invalid metric ends suffix analysis and appends null to each mapped scalar series to prevent a healthy prefix from passing on incomplete data. Earlier valid out-of-range observations still report anomaly. The receipt records the line number and reason. The limits are 64 MiB, 100000 lines, and 1 MiB per line. Symlinks are rejected.

## What file logs can establish

| Question | Evidence available from the importer |
|---|---|
| Do logged gradient, KL, or clip metrics cross a threshold while reward rises? | Retains mapped finite scalars per record and checks frozen thresholds |
| Are training records missing, null, duplicated, or missing fields? | Flags incomplete observations. Root cause needs separate evidence. |
| How many optimizer updates succeeded? | Reports log record count and step span. Exposure remains empty. |
| Did every rank apply its update and is the full optimizer state correct? | These require rank and optimizer receipts. full_optimizer and backbone_update are outside the import scope. |
| Did rollout use the synchronized policy, and was reward computed correctly? | These require real rollout, reward, update, and sync events. |
| Did the run crash after its last log, or reach its termination condition? | These require a completion receipt. |

`orjson` serializes NaN/Inf as null. A null in this file is ambiguous between a missing and nonfinite original value and yields unknown. To identify nonfinite values, count them on the training worker holding the tensor before serialization and import the finite explicit count through the fixed mapping. Mean reduction can also hide rank-local anomalies. [orjson float behavior](https://github.com/ijl/orjson#float)

The results directory contains the manifest, plan, evidence, report.json/report.md, verl-spec, and verl-receipt. The receipt stores the SHA256 of the parsed bytes, spec fingerprint, accepted and ignored counts, and limitations. `verify-verl` checks artifact consistency and deterministic replay. Authentication of the model, chip, data, and deployed commit requires independent checks. CLI status 0 can include unknown or uncovered, so an automated gate must read report.overall.

## Integrating the full online loop

```mermaid
flowchart LR
  T[Existing verl / Ascend training task] --> F[Existing file logger]
  F --> I[import-verl scalar import]
  I --> E[Conditional evidence and report]
  T -.Pending target environment integration.-> W[Rank update results and rollout sync receipts]
  W -.Aggregated by one owner.-> J[rl-events/v1]
  J --> C[import-events correlation and exposure counts]
  C --> E
  E --> V[Original artifact verification]
```

File logs complement the [online event interface](online-events.md). For deployment, pin the target source and synchronous training configuration, then capture rank update results, policy identity, and rollout ACKs at the components that own the state. Driver returns and general metric logs are separate observations. Async, pipelining, and multiple minibatch updates require their own correlation contract. The current synchronous protocol represents one set of updates per iteration.
