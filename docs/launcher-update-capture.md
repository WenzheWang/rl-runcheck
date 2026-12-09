# Capture a live rollout update

Use one attempt-owned directory to retain the actor export, the payload actually written into the IPC buffer, the post-load worker weight, and the first two newly scheduled requests. The launcher records a token trajectory when each captured request returns. After the training parent reaches a terminal state, join its Slurm export with the update evidence and run the audit on CPU.

The current collector targets synchronous, co-located BF16 Qwen3, one GPU, native rank-local vLLM weight loading, and a dense parameter whose name is identical at the actor and rollout boundaries. Bind the exact runtime source before adding hooks elsewhere.

## Hook placement

| Boundary | Where to call the collector |
| --- | --- |
| Actor export | Pass the full-weight iterator through `launcher_capture.actor_weights` for the selected numbered update. The selected tensor is fingerprinted in the worker's BF16 representation before transfer. |
| IPC sender | Enclose the native sender in `launcher_capture.sender` using the same step. Call `record_transfer` after the selected slice has been copied into the send buffer and before that buffer can be reused. The wire receipt stores the actual byte digest, dtype and shape. |
| Inference receiver | Pass the update step through the native update RPC. Call `activate` after the real receiver finishes loading and post-processing. It fingerprints the live parameter and records the execution-side policy association on the actual model runner. |
| First requests | For each new request, carry the initiating server's request and step through sampling metadata using `mark_request`. The worker looks at actual scheduled requests and samples the active weight just before the first execution. A missing or foreign marker invalidates first-request coverage. After completion, pass the observed prompt and response token IDs to `record_trajectory`. |

Set `RUN_CHECK_CAPTURE_DIR` to a private, precreated attempt directory. The emitter creates a new subdirectory for each update and writes one immutable file per event. Task-specific hooks must retain worker and step ownership during publication. Source and attempt identities belong with the run's effective configuration and original artifacts. For device or framework changes, first confirm actual routing and use clean, fault, and repaired controls.

## Audit a terminal receipt

Export the exact Slurm parent with `sacct -X -P` and columns `JobIDRaw,State,ElapsedRaw,AllocTRES,Start,End,ExitCode`. Pass the parent's decimal job ID explicitly.

```sh
rl-fault-proxy check-launcher-update CAPTURE_DIR/update-00000001 \
  --sacct PARENT_ACCOUNTING.psv --job-id TRAIN_PARENT_ID \
  --previous-update CAPTURE_DIR/update-00000000
python scripts/audit_launcher_capture.py CAPTURE_DIR \
  --sacct PARENT_ACCOUNTING.psv --job-id TRAIN_PARENT_ID
```

The checker compares actor, transfer, loaded worker bytes and request-time weights and policy association. The same request IDs bind the two trajectories. For a BF16 wire tensor, its raw digest also has to agree with the normalized transfer receipt. The parent accounting reports allocated GPU seconds. A policy mismatch at first execution is distinct from a mismatch in the sampled weight. A publication with no subsequent rollout reports missing requests.

The audit returns a first boundary and preserves separate incomplete-evidence and allocation results. A single sampled parameter and two requests define the scope of this receipt. Keep original payload fingerprints, request tokens and private paths in the attempt directory. Use the output digests and token counts for aggregate reporting.

## Distinguish stale weights from a stale policy marker

The batch auditor automatically supplies the adjacent previous update. A single-update audit can supply it with `--previous-update`. A stale worker diagnosis requires that the actor and normalized IPC receipt agree on the current weight, the loaded worker weight differs from that expected value, and the request-time reads agree with the loaded worker. The loaded bytes must also match a verified preceding update of the same parent job, worker and sampled parameter. The audit records the supporting prior bundle digest. When the earlier snapshot cannot establish that match, the diagnosis remains a worker weight mismatch.

An isolated policy marker mismatch has matching actor, transfer, worker and request-time weight receipts. A request-time weight change after a healthy post-load readback is reported as request weight drift. These diagnoses retain the existing first boundary and pass/fail status.

A terminal single-GPU parent can fail after recording a complete, matching earlier update. The checker can still use that update as the prior worker snapshot and reports the failed parent separately.
