# Replay a diffusion LoRA reload

The `diffusion` diagnostic follows one BF16 LoRA-A slice from the actor's
intended update to the active GPU buffer. Use it with a dense, unmerged
PEFT adapter at TP=1.

```sh
python -m rl_fault_proxy.diagnostic_evidence diffusion receipt.json
```

The command reads an existing receipt. A well-formed receipt prints a
diagnostic and exits zero. `blocked` identifies the first inconsistent
reading. `awaiting_evidence` identifies the first missing reading.
`worker_observed` means that the v2 receipt's identities and sampled bytes
agree. `sample_hashes_agree` means that a legacy v1 receipt agrees on the
hashes, with no independently recorded receiver identity to compare. The
last successful check is in `last_verified_stage`. Invalid or unpaired
readings cause an input error and exit code 2. Unsupported versions and
layouts return `unsupported`. The diagnostic leaves the root cause and
parent job state undetermined.

## Capture the receipt

Use one request and update for all observations. Keep the original capture
with the checkpoint revision, effective settings and software pins so an
independent reviewer can trace the reported bytes to their source.

| Reading | Where to sample | Boundary if the comparison fails |
| --- | --- | --- |
| Actor expectation | Intended adapter tensor before choosing a payload for publication | First reading |
| Publication | Tensor given to verl's `BucketedWeightSender.async_send_weights` | `publisher_payload` |
| IPC receiver | Reconstructed tensor inside the actual bucket-receiver callback, before the transfer buffer can be reused | `ipc_receiver` |
| Active adapter and readback | The request's adapter ID and the selected layer's GPU buffer after adapter activation and before denoising | `active_adapter` or `worker_readback` |

The JSON receipt has `schema: "verl-omni-diffusion-lora-a/v2"`,
`mode: "diffusion-unmerged-peft-tp1"`, `request_id`, `stage_id`,
`transfer_id`, `worker_instance`, `adapter_id`, and the sample coordinates.
Use the same transfer identifier as the sender and receiver. The coordinates are
`update_id`, `module`, the two-integer logical `shape`, `row`, `offset` and
`count` (1 to 64 contiguous elements in one row). Stage, row and offset
are zero-based. The adapter ID is a positive integer.

- `actor`, `publisher`, `receiver` and `active_worker` each carry the sample
  coordinates, `transfer_id`, `stage_id`, `adapter_id`, `dtype: "bfloat16"`,
  and the lowercase SHA-256 of the sampled BF16 bytes in `sha256`.
- `receiver` records the worker process identity in `worker_instance` and
  `read_at: "ipc_bucket_callback"` while sampling the actual received bytes.
- `active_worker` adds the request ID, worker process identity, and
  `read_at: "after_activation_before_forward"`. Its adapter ID is the one
  actually active. An explicit null means the request observed no active adapter.
- Omit an observation or use null when it was not captured. A subsequent
  reading cannot fill an earlier gap. If an earlier pair already differs,
  the tool reports that divergence even when downstream observations are
  missing.

A producer may also retain `latent_sha256` and `latent_shape`. This command
does not compare denoise outputs, validate a checkpoint, or promote
diagnostic policies. Packed or merged adapters, tensor-parallel slices,
LoRA B and quantization scales require their own checks.

The legacy v1 format uses `ipc_receiver_sha256` in place of the `receiver`
object, has no `transfer_id`, and records `stage_id` and `worker_instance`
only at the receipt or worker level. Replay preserves hash comparisons from
these older captures. Retain the v1 evidence as collected and capture v2
to check transaction and worker identity.

## Replay a first FlowGRPO LoRA B step

The separate `diffusion-step` command reads an existing run directory with
`exit-code` and `trace/pid-*.jsonl`. It needs Python 3.10+ and no PyTorch or
NPU runtime:

```sh
python -m rl_fault_proxy.diagnostic_evidence diffusion-step RUN_DIR
```

The trace contract is one step-1 publication of an unmerged BF16 rank-8,
alpha-16 LoRA B tensor under a declared TP=1 setup. The reporter associates
the publication with a prior changed optimizer sample by process, order,
tensor identity and digest. When the optimizer records carry step or transfer
identities, those must also match. The command checks the raw digest at
publication and IPC receipt, verifies installation and checks the active B
digest for a later captured GPU request. Legacy optimizer records omit step
and transfer identities, and the trace covers only the requests it records.
The installed and used adapter records must both report rank 8 and alpha 16. The `publisher_b` record
must provide `expected_runtime_sha256` for the producer's PEFT scaled B
sample. Replay compares that reported digest to `used_active_b.sha256`.
**It cannot recompute the scaling transform from digests alone**, and it
cannot verify TP=1 from this trace layout. Preserve raw operands and
topology records if those claims need independent verification.

The output uses the same diagnostic fields as `diffusion`: `blocked` gives
the first failed link, `awaiting_evidence` the first absent link, and
`worker_observed` means all reported links matched. `root_cause` stays null.
Malformed JSONL, bad or duplicate paired records, missing required fields,
or missing trace files give an input error and exit 2. A nonzero job exit
reports `blocked` at `job_exit`; it cannot establish a successful update.
See the [editable synthetic fixture](../examples/diffusion-lora-reload/README.md)
for deterministic positive and negative replay cases. Its digest strings
are comparison placeholders, not tensor hashes or device evidence.
