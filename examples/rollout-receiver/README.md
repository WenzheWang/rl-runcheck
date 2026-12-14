# Replay rollout receiver admission

A request can acquire a rollout handle before weight publication and arrive after one replica has resumed. This command checks an archived two-replica vLLM 0.33 receiver probe. It compares the original enqueue count and the native generation counter in the same metric series. For healthy and repaired arms it also checks both workers' active parameter digests and the fixed eight-token trajectories.

The bundled receipt is synthetic. The `rollout-receiver/v1` receipt binds each arm to a case and receiver. The original device receipt predates row identity fields. Its replay is limited to the exact archived SHA-256 and uses the original probe's case assignments. The probe samples one parameter and submits to two TP1 receiver processes. Production Ray transport, asynchronous cancellation and checkpoint manager integration require their own device evidence.

```sh
rl-runcheck diagnose --exit-policy ci receiver-admission examples/rollout-receiver/receipt.json --case repaired
```

| Case | Result with `--exit-policy ci` |
| --- | --- |
| `healthy` and `repaired` | 0 for one original enqueue and eight matching tokens per replica |
| `old_during_resume`, `old_after_commit`, `new_during_resume`, `missing_lease`, `wrong_worker` | 10 for a receiver rejection or a failed check |
| `missing_readback` | 20 when the gate stays closed and the readback is incomplete |
| Any case with a counter reset or changed metric series | 2 for an invalid receipt |

Read `observed_boundary.stage`, `observed_boundary.replica` when present, and `next_action` for the next observation to collect. A rejected request with a nonzero counter delta points to the native submission or generation boundary. A missing counter remains missing evidence.
