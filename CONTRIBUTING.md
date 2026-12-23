# Contributing

Keep the core on Python ≥3.10 and its standard library. Use optional adapters for training frameworks, models, and diagnostic tools. Load accelerator libraries only when a workflow needs them.

When changing how checks reach a verdict, first write an example the current check would misclassify, then add a test. Cover missing evidence, configuration mismatches, inactive conditions, invalid state mappings, skipped operators, gaps in LoRA coverage of full-parameter training, and anomalies already observed under an insufficient budget. Claims of passing actual training require evidence from a real run on the corresponding revision.

From the repository root, run the CPU tests with Python 3.10 or later. Use an
absolute source path so subprocesses can import RunCheck when they change directories.

```sh
PYTHONPATH="$PWD/src" python3 -m unittest discover -s tests -v
```

CPU tests cover contracts and workflows. Training numerics, NPU performance, and
distributed correctness each require receipts from real hardware.

Run full validation with `python3 scripts/validate_cpu.py --out artifacts/check-001`. Add `--package` in an isolated environment that already has the build dependencies. The script saves test counts, stdout and stderr, source fingerprints, synthetic cases, and results for positive and negative checks. Use a new output directory for each run.

When a supported workflow changes, review the executable path, paired examples, README and compatibility guide, and any diagrams that show the changed behavior. Keep evidence scope and next actions consistent across them. Check the affected examples in an isolated installation and inspect changed diagrams at their full aspect ratio before delivery.

Exclude real checkpoints, data, full tensor dumps, access tokens, and private failure logs from commits. Validation artifacts belong in `artifacts/`, which Git ignores by default. Review provenance and licensing separately before publishing fault samples.

Project-owned code uses [Apache-2.0](LICENSE). The project synthesizes the examples included in the public release. Before incorporating third-party source, weights, or run artifacts, verify licensing, ownership, and redistribution terms.

## Contribute a reproducible fault

A minimal contribution consists of a replayable failure and a control. Maintainers use them to decide whether to add a case, revise the checks, or submit a fix upstream to the project that runs the code.

1. Record the model, framework revision, hardware, precision, execution stage, and trigger. State the redistribution permissions for the run records.
2. Provide a baseline and a control that changes one factor. Identify the observation that distinguishes the two explanations. Document any explanations the evidence leaves open.
3. Include the smallest publishable input, commands, expected output, and units. State whether the evidence comes from archival replay, software simulation, or actual device execution.
4. Account for resources consumed by successful attempts, failures, and retries. Use unknown when accounting records are unavailable.
5. Explain the decision the case supports and when target hardware is still required. Put reproduction cases visible during development in the development set. An independent evaluator manages the held-out set.

## Add a new backend

Define the input scope using one existing success and one real failure. The adapter records the effective configuration, revision, stage, and original artifact digests. It represents terminal job state separately from root-cause evidence. The same cases must be reproducible on CPU. When the version or fault condition differs, report the missing observation and an actionable next step so the current troubleshooting workflow can take over.

Use the same public entry point to import receipts from different backends. Start by checking whether the adapter and its tests can contain the change. If the core needs to change, identify the shared information missing from the existing contract in the PR and add a regression test that covers both an existing backend and the new one. Keep the task and scoring fixed for cross-backend comparisons and leave independent scoring to the evaluator. When a strategy changes the next experiment, historical results must remain reproducible with the original version. [Repository responsibilities and release criteria](docs/architecture.md#code-boundaries-for-the-first-open-source-release).
