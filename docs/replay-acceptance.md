# Accepting RL runs and diagnosis results

## Recompute observed RL updates

`rl-fault-proxy replay-verl-lifecycle EVIDENCE --spec SPEC.json` reads raw events from single-node verl observer v1. Put `sacct.psv` at the evidence root. Each process attempt has one direct child directory containing `run-clock.json`, `exit.json`, `metrics.jsonl` and `events/rl_obs_*.jsonl`. Use the same collector source revision and clock origin for cross-process events in a segment.

The specification contains `schema_version: 1`, `algorithm: "grpo" | "ppo"`, `expected_steps`, `group_size`, `reference`, ordered `segments`, and `parent_jobs`. List all allocated parent jobs in the scope, including failures, cancellations, retries and delivery. PPO requires observed value forward and critic optimizer calls. GRPO steps are confirmed from observed updates. Count logged complete updates, consumed trajectories and response masks in the denominator.

Exit 0 means the declared steps, exit records and accounting are complete. Exit 1 means the evidence is valid but falls short of acceptance. Exit 2 indicates conflicting inputs or evidence. If `expected_steps` exceeds the observed count, the result retains the observed count and returns `incomplete`. Reports retain the SHA-256 of inputs for independent recomputation.

The result reports observed optimizer calls, consumed examples and publication stages. Weight changes, consumption of the next policy and native low precision need separate device-side weights, scales, trajectory versions and kernel operand evidence.

## Time an independent comparison

`rl-fault-proxy score-diagnosis PROTOCOL.json SUBMISSIONS.json --sacct SACCT.psv` recomputes all arms from the same frozen protocol. The protocol defines `arms`, `cases` and `shared_parent_jobs`. Each case carries `id`, `family`, `source_kind`, `truth` and `truth_location`. The evaluator freezes cases and stage truth before reading outcomes. Archive, live, injected and synthetic sources remain separate.

Submissions contain the protocol's `schema_version`, `protocol_sha256` and `runs`. Each arm and case records `arm`, `case_id`, `wall_s`, `submissions` and `parent_jobs`. Record `elapsed_s`, `prediction` and `location` for each submission, using the same point of first evidence visibility. Score the first alarm and first correct localization separately. An unknown final verdict on a known fault counts as missed. Report final and ever-raised false alarms on healthy cases separately. Include failed, retried and canceled allocations. Shared history is separate and missing accounting stays unknown.

Use protocol v2 for a same-budget comparison. The protocol fixes `resource` to `gres/gpu` or `gres/npu`. Each case adds `"limits": {"max_wall_s": 600, "max_device_seconds": 2400}` if the evaluator allows 10 minutes and 2,400 accelerator-seconds for each arm. Device-seconds sum allocated device count × elapsed seconds across the case's parent jobs. Freeze these fields before any arm starts. Record the complete job inventory, including attempts that failed, and verify explicitly empty inventories for CPU-only cases.

Each case reports `budget_status` and `budget_reasons`. A known breach yields `over_limit`, while insufficient accounting yields `unverified` in the absence of a known breach. `within_limits` requires complete accounting for the declared jobs. An accounting export missing a declared parent is invalid. The report also gives arm-level and overall status. CLI exit 0 means it produced a report, so consumers should inspect the status field before using timing to claim a gain. Protocol v1 continues to score outcomes without assessing a budget.

Each known fault ends in one of three localization outcomes. A correct final location counts toward `final_location_accuracy`, which divides the number of correct final locations by all known faults. The rate is `null` when there are no known faults. A reported but incorrect final location counts toward `mislocalized_faults`. A missing final location counts toward `unlocalized_faults`, including a fault reported without a location, an unknown or healthy verdict, or no submission. Healthy cases contribute to false alarm metrics. The existing first-correct timing still records a correct location even if a later submission changes it.

`quality_transitions` compares each arm after the first with its immediate predecessor in the protocol's named-arm order. Each transition names `previous_arm` and `arm`, lists every frozen `case_id` with its `degradations`, and collects cases with at least one degradation in `regressed_case_ids`. An empty degradation list means none of the tracked outcomes newly worsened. The possible labels are `new_wrong_location`, `new_unlocalized_fault`, `new_explicit_false_negative`, `new_false_positive`, `new_ever_false_alarm`, `new_unresolved`, and `lost_correct_final_location`. Labels follow the existing per-case final-verdict and ever-alarm classifications; more than one can apply to a case. Check the case lists even when arm-level accuracy or error counts tie, since improvements on other cases can offset a regression in the aggregate. These comparisons report submitted outcomes only; source kind alone does not establish a probe or live-run claim.

## Install and verify the preview

With the wheel installed, run `rl-fault-proxy replay-example critic-backend` outside the checkout. Expect `synthetic_packet_consistent` and 30 simulated card-seconds across three jobs. Run `rl-fault-proxy replay-example small-to-large` and check the same verdict and a fault on iteration four. The default examples test inputs, arithmetic and CLI behavior using synthetic evidence. Pass an authorized archive with `--receipt`.

Maintainers run `python3 scripts/validate_cpu.py --package --out artifacts/preview-validation` with Python 3.10 or 3.12, Git, `setuptools>=77` and `wheel`. It builds the sdist, builds a wheel from that sdist and installs it in isolation for replay. Check the final commit, validation record, both distribution digests, Apache-2.0 notice and shareable examples before release. The owners retain raw logs, checkpoints, low-precision weights and held-out cases.
