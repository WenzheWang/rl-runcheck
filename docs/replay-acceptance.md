# Accepting RL runs and diagnosis results

## Recompute observed RL updates

`rl-fault-proxy replay-verl-lifecycle EVIDENCE --spec SPEC.json` reads raw events from single-node verl observer v1. Put `sacct.psv` at the evidence root. Each process attempt has one direct child directory containing `run-clock.json`, `exit.json`, `metrics.jsonl` and `events/rl_obs_*.jsonl`. Use the same collector source revision and clock origin for cross-process events in a segment.

The specification contains `schema_version: 1`, `algorithm: "grpo" | "ppo"`, `expected_steps`, `group_size`, `reference`, ordered `segments`, and `parent_jobs`. List all allocated parent jobs in the scope, including failures, cancellations, retries and delivery. PPO requires observed value forward and critic optimizer calls. GRPO steps are confirmed from observed updates. Count logged complete updates, consumed trajectories and response masks in the denominator.

Exit 0 means the declared steps, exit records and accounting are complete. Exit 1 means the evidence is valid but falls short of acceptance. Exit 2 indicates conflicting inputs or evidence. If `expected_steps` exceeds the observed count, the result retains the observed count and returns `incomplete`. Reports retain the SHA-256 of inputs for independent recomputation.

The result reports observed optimizer calls, consumed examples and publication stages. Weight changes, consumption of the next policy and native low precision need separate device-side weights, scales, trajectory versions and kernel operand evidence.

## Time an independent comparison

`rl-fault-proxy score-diagnosis PROTOCOL.json SUBMISSIONS.json --sacct SACCT.psv` recomputes both arms from the same frozen protocol. The protocol defines `arms`, `cases` and `shared_parent_jobs`. Each case carries `id`, `family`, `source_kind`, `truth` and `truth_location`. The evaluator freezes cases and stage truth before reading outcomes. Archive, live, injected and synthetic sources remain separate.

Submissions contain `schema_version: 1`, `protocol_sha256` and `runs`. Each arm and case records `arm`, `case_id`, `wall_s`, `submissions` and `parent_jobs`. Record `elapsed_s`, `prediction` and `location` for each submission, using the same point of first evidence visibility. Score the first alarm and first correct localization separately. An unknown final verdict on a known fault counts as missed. Report final and ever-raised false alarms on healthy cases separately. Include failed, retried and canceled allocations. Shared history is separate and missing accounting stays unknown.

Each known fault ends in one of three localization outcomes. A correct final location counts toward `final_location_accuracy`, which divides the number of correct final locations by all known faults. The rate is `null` when there are no known faults. A reported but incorrect final location counts toward `mislocalized_faults`. A missing final location counts toward `unlocalized_faults`, including a fault reported without a location, an unknown or healthy verdict, or no submission. Healthy cases contribute to false alarm metrics. The existing first-correct timing still records a correct location even if a later submission changes it.

## Install and verify the preview

With the wheel installed, run `rl-fault-proxy replay-example critic-backend` outside the checkout. Expect `synthetic_packet_consistent` and 30 simulated card-seconds across three jobs. Run `rl-fault-proxy replay-example small-to-large` and check the same verdict and a fault on iteration four. The default examples test inputs, arithmetic and CLI behavior using synthetic evidence. Pass an authorized archive with `--receipt`.

Maintainers run `python3 scripts/validate_cpu.py --package --out artifacts/preview-validation` with Python 3.10 or 3.12, Git, `setuptools>=77` and `wheel`. It builds the sdist, builds a wheel from that sdist and installs it in isolation for replay. Check the final commit, validation record, both distribution digests, Apache-2.0 notice and shareable examples before release. The owners retain raw logs, checkpoints, low-precision weights and held-out cases.
