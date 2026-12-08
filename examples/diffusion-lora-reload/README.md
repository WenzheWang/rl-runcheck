# Synthetic FlowGRPO LoRA B replay

This editable fixture has invented process IDs, names, transfers and digest strings. The digests are placeholders for comparing links; they are **not** hashes of included tensor bytes. It exercises the read-only parser and boundary logic without PyTorch or a device.

Install the wheel and enter the unpacked source distribution, then run:

```sh
python -m rl_fault_proxy.diagnostic_evidence diffusion-step examples/diffusion-lora-reload
```

From a source checkout without an installed wheel, prefix the command with `PYTHONPATH=src`.

The expected result is `worker_observed`, with `last_verified_stage: rollout_consumption`. Edit a JSONL record and rerun to inspect the first boundary:

| Edit | Expected result |
| --- | --- |
| Change step-1 `publisher_b.sha256` to another valid digest | `blocked`, `publisher_payload` |
| Change `receiver_b.sha256` | `blocked`, `ipc_receiver` |
| Change `adapter_installed.alpha` | `blocked`, `adapter_install` |
| Change `used_active_b.sha256` | `blocked`, `rollout_consumption` |
| Remove `used_active_b` | `awaiting_evidence`, `rollout_consumption` |
| Change its `transfer` to an unpublished value | input error, exit 2 |
| Break JSON or remove required fields | input error, exit 2 |

This fixture shows comparison behavior only. It does not establish a real optimizer update, PEFT scaling calculation, TP topology, or GPU request.
