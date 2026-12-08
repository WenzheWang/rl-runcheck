# Integrating training observations

The primary integration target is verl on Ascend. Import existing logs using the [verl file contract](verl-file-import.md), then capture the evidence needed for numerical parity or to link events across a full update. Choose the entry point by evidence type. The importers do not require a slime run.

## Numerical evidence from an existing probe

Use `import-probe` to import JSON artifacts from a compatible probe. The importer recomputes deviations and checks ranks, tokens, masks, and the forward reference. Missing observations remain null. The importer reports coverage in F mode based on the numerical observations it can recompute. See [native probe import](native-probe-import.md) for commands and the protocol.

Use `plan` to freeze the configuration identity. The importer calculates the same `canonical_hash(manifest)`, sets `manifest_sha256` and `run_id` in the evidence, and passes it to `assess`. The import backend reads explicit artifacts and performs no shell execution or private-log discovery.

## The verl and Ascend training path

Keep sampling, reward, optimization, distributed execution and checkpoint management in the framework. The core manages cases and evidence. `import-verl` and `verify-verl` read aggregate metrics from verl's file backend without importing framework dependencies or modifying the training loop. See [verl file import](verl-file-import.md) for setup, reference source hashes and the contract. This importer cannot establish successful updates or rank and synchronization coverage.

The trainer and the importer have separate responsibilities. A backend's `execute(manifest)` returns normalized evidence. A real executor also needs a contract for model paths, configuration, artifacts, lifecycle, job ownership, cancellation and recovery. The v1 manifest has no fields for launching real training.

Online training can use the synchronous event interface in [EventWriter](online-events.md). Freeze expected members, the initial state, and algorithm, reward and sampling identities in `manifest.event_contract`. Build events from completed sampling, reward, rank updates and synchronization acknowledgments. A single driver owns the ledger. Workers should not append concurrently to one file. Use `import-events` to check the window and `verify-events` to verify the artifact. Both consume evidence supplied by the caller.

Capture state on the rank or worker that owns it. A driver checkpoint callback may lack gradients or routing state, and an async save callback does not establish durability. msProbe may supply observations. Link its outputs to the case, step, rank and model version.

The [FSDP gradient capture patch](verl-worker-capture.md) is the first opt-in integration for a pinned upstream revision. It generates a patch only for matching source bytes and captures local gradient counts after unscaling and before clipping. Local call counts do not establish a successful update or synchronization.

## Candidate builders and failure cases

Reuse an existing pruned model first. Record the source revision, retained layers and experts, top-k, shared experts, attention types, precision path, trainable parameters and mapping. Choose retention per architecture and trigger.

Start a catalog with a reproducible natural failure, a healthy control and a labeled injection. Report natural failures, stress cases reachable from valid history and synthetic injections separately. Judge a proxy by whether it preserves the original trigger. The bundled synthetic replays illustrate the evidence format.

## Search and agents

Start with a fixed candidate set, checker and budget. Tools such as Optuna or Hypothesis can propose candidates or state sequences. The searcher supplies a plan to the executor. Freeze tolerances, failure metrics and held-out data outside the search. Improve observations before training a predictor on a failure set without reliable labels.

For self-improvement, freeze the evaluation boundary, test on new models or failures, and keep strategy versions and rollback evidence. Strategy selection and evaluation support in this repository should be judged by the [end-to-end evidence](rl-rsi-end-to-end.md).

## Minimum acceptance milestones

1. CPU replay: reproduce healthy, faulty and missing synthetic evidence, native JSON import, verl file import, synchronous event checks and artifact tampering detection.
2. Real import: ingest one healthy and one faulty run from the target verl branch with deployment versions and capture coverage. Collect F numerical parity and S online observations for the actual failure.
3. Real closed loop: on the same A5 environment, run a pruned model, reproduce the failure and compare a healthy control.
4. Rule evaluation: choose candidates using development cases, then measure misses, false alarms, peak memory and card-hours on held-out failures and models.

Record evidence at each milestone with its own hardware and scope.
