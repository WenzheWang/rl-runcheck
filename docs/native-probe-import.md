# Native probe JSON import

`import-probe` reads JSON artifacts from compatible probes, independently computes the configured numerical observations, and produces common evidence and verifiable artifact fingerprints. Its only inputs are JSON. It runs independently of the original probe and training framework.

This probe uses response NLL and fixes rewards at zero. Imports always report F as the actual mode. S/R/L requests are uncovered because the modes differ. Two rollout rounds provide no long-horizon RL or actual optimizer_updates evidence.

## Reproducible synthetic workflow

Run from the repository root using fresh directories.

```bash
export PYTHONPATH="$PWD/src"
python -m rl_fault_proxy.demo_probe artifacts/native-demo
python -m rl_fault_proxy import-probe \
  artifacts/native-demo/manifest.json artifacts/native-demo/probe-run \
  --spec artifacts/native-demo/import-spec.json --out artifacts/native-import
python -m rl_fault_proxy verify-import artifacts/native-import \
  --source-run-dir artifacts/native-demo/probe-run
```

The expected result is **3 F passes, 1 L uncovered, overall=uncovered**. CLI exit status 0 indicates the check completed without finding an anomaly. A verified result from `verify-import` confirms artifact consistency and deterministic recomputation. Hardware and scientific claims require separate checks.

The following example includes an explicit numerical anomaly.

```bash
python -m rl_fault_proxy.demo_probe artifacts/native-fault --scenario logprob_error
python -m rl_fault_proxy import-probe \
  artifacts/native-fault/manifest.json artifacts/native-fault/probe-run \
  --spec artifacts/native-fault/import-spec.json --out artifacts/native-fault-import
```

Expect exit status 1 and anomaly (synthetic) from the last command. The source summary.json still reports PASS. The importer's independently computed worst forward error reveals the anomaly. All examples use synthetic JSON in the producer's format.

## Native artifacts and supported inputs

The current adapter supports JSON with `contract.schema=1`, `rounds=2`, and `mode=fixed/update`. The configuration must include a positive integer batch_size. The spec pins the hash of the original contract bytes. Unknown protocols are rejected.

| Input | Handling |
|---|---|
| contract.json | Pin raw bytes by SHA256 and check the supported protocol and configuration |
| rollout-N.json | Token fingerprint, response length, mask, and policy version |
| pairs-N-rank-R.json | Verify DP sharding, filename and rank, sample identity, and response token ID shape. Recompute errors. |
| forward-N-rank-R-mb-M.json | For each rank, verify samples against the rollout reference and check consecutive microbatch numbers. Recompute forward observations. |
| weights-N-rank-R.json | Check completeness of the reported ranks and coverage of the observed pair ranks. Compare sampled parameter fingerprints. |
| process.json / driver-completed.json | Native process success and training loop completion claims |
| error-*.json | Count native rank error artifacts |
| summary.json | Retain the fingerprint only. Compute the verdict independently of PASS/FAIL in the summary. |
| .pt, other code or data | Outside the import contract |

Forward rows use the loss-hook layout, which omits `total_length`. Pairs rows require that field. Pin the probe version used in your deployment.

The importer accepts at most 1024 matching JSON files, up to 32 MiB per file and 128 MiB in total. It rejects inputs over these limits, symlinks, and changes during import. Use a run directory that has finished and stopped receiving writes. Missing data becomes null in observations and is listed in receipt issues. Valid observations that exceed a limit can still flag an anomaly.

## Metrics and capabilities

- `recompute_mean_abs / recompute_max_abs` measure mean and maximum absolute error for valid response tokens in each round.
- `forward_mean_abs / forward_max_abs` compute the same statistics from the loss-hook forward pass.
- `policy_version_refresh` reports whether the versions differ when each round has exactly one policy version. Missing or mixed versions yield null.
- `sampled_weight_change` reports whether sampled parameter fingerprints changed for all declared ranks. Its scope is the samples alone.
- `native_process_success / driver_completed / native_rank_errors` report process and artifact status. An anomaly needs further evidence to attribute it to an A5 operator.

Available conditions include native_json_artifacts, native_fixed_mode/native_update_mode, observed_fixed_token_round (at least one valid paired forward comparison), and complete_two_round_forward (full paired forward observations in both rounds). Capabilities include response_logprob_recompute, response_logprob_forward, and sampled_weight_observation. The first two capabilities indicate the presence of valid observations. Missing rounds remain null and cannot pass, while confirmed anomalies in another round remain visible. Require complete_two_round_forward explicitly when a case needs both rounds. A case that requires only an observation establishes coverage for the observations it receives.

Backbone updates, full optimizer coverage, and online RL are outside the import scope, including backbone_update and full_optimizer. Gradient `.pt` files and grad_norm are outside the inputs and outputs. Generated token counts are emitted only for complete rollout records. They sum producer-reported response lengths, while runtime events and performance require independent measurements.

## Bind a real run to the configuration

For real imports, prepare a manifest with `backend=import` and a strict spec. The `adapter` value identifies the supported input contract.

```json
{
  "schema_version": 1,
  "adapter": "glm53-native-json/v1",
  "origin": "imported",
  "producer_revision": "actual probe version or recorded source fingerprint",
  "contract_sha256": "64-character SHA256 of the original contract.json bytes",
  "bindings_sha256": "result of bindings_hash(manifest)",
  "mapping_valid": true
}
```

`bindings_hash` pins the manifest's model, proxy, and evaluation. The collector must verify the model, data, and mapping. Spec fields, producer_revision, and token_hash are assertions from the collector. Authenticate deployments and model equivalence separately from recomputing the hash. Checks with mapping_valid=false do not pass.

Outputs include the manifest, plan, evidence, report.json/report.md, import-spec, and import-receipt. The receipt records hashes and sizes for the JSON bytes read, missing or inconsistent inputs, and scope limits.

`verify-import` reimports the original directory and compares the receipt, evidence, plan, verdict, and Markdown. It detects changes to source files or generated artifacts within the input contract. An attacker who can rewrite all inputs and receipts can evade these checks. Files outside the contract, including `.pt`, are outside the integrity check.
