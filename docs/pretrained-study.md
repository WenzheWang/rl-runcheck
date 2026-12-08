# Small-to-large study with a pretrained model

The study runner runs short online RL on a pretrained model and checks whether the original and a layer-reduced proxy detect the same injected fault. It records model construction, training observations, diagnosis, and cost.

## Study and evidence

Pin the revision and weight SHA-256 of the pretrained model, then freeze data, reward, sampling, seed, code, and dependencies. The example configuration uses [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). The reference model keeps all layers. The runner selects proxy layers before moving the model to GPU and uses the same precision and full-parameter AdamW updates for both models.

| Condition | Reference model | Layer-reduced proxy |
|---|---|---|
| Healthy | Run for the configured update budget | Same update budget |
| Injected | Introduce Inf in a gradient at the configured attempt | Same injection position and type |

Each iteration generates a response, scores it, runs REINFORCE backward over response tokens, checks and clips gradients, updates weights and reads back local rollout state. The invalid update must leave parameters untouched. Healthy and injected runs start from the same state.

The toy task gives a higher reward for the exact target number and a positive floor otherwise, which exercises the training path. To assess convergence or task quality, use a suitable independent evaluation. This runner uses Hugging Face Transformers directly. [verl worker capture](verl-worker-capture.md).

## Run the study

In a CUDA environment with BF16 support, copy the example to a local configuration. Set `model.path` to the downloaded model directory, replace the placeholder `weights_sha256` with the actual file digest, and verify the tokenizer and config identities. Adjust `candidate.keep_layers`, `execution.steps`, and `execution.fault_step` to set the proxy depth, update budget, and injection position. [Example configuration](../examples/study-qwen05b.json).

```sh
PYTHONPATH=src python -m rl_fault_proxy run-study \
  /path/to/local-study-spec.json --out /absolute/new-study-output
PYTHONPATH=src python -m rl_fault_proxy verify-study /absolute/new-study-output
```

Choose a new output directory. The four trials run serially and stop on execution failure, keeping collected artifacts. Run `run-hf-trial --help` to run one trial in a new directory. A successful `run-study` exit means the study and evidence checks finished. In injected trials, an `anomaly` is expected.

## Interpret the results

- `numeric` covers nonfinite, missing and counted gradient elements. `control` checks the loop.
- `version` checks model identity and update ordering. A trial that stops at the injected fault stays `uncovered` for completing the update budget.
- AdamW observations contain dtype counts instead of complete state tensors. `full-optimizer-unobserved` stays `uncovered` even in healthy trials.
- Actor and rollout share one local model object. Readback covers local state. Distributed transfer and cross-device parity require their own checks.
- Record parameter count, peak allocated and reserved GPU memory, and wall time. Wall time includes loading, hashing and checkpoint checks, so use it as end-to-end trial cost.

`study-report.md` and `study-summary.json` compare trials. `progress.json` retains responses, rewards, update counts, gradient health and state changes. `verify-study` recomputes results from saved events and checks reports and file hashes. It does not retrain, re-authenticate weights or certify a remote revision.

To evaluate natural-fault recall, replace the injection with a reproducible failure from an existing checkpoint or rollout, then use independent faults and models outside candidate selection.
