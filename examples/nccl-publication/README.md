# Replay a sampled NCCL publication

```sh
rl-runcheck diagnose --exit-policy ci nccl-publication examples/nccl-publication/receipt.json --epoch 2
```

The example describes one sender publishing one tensor to two rollout replicas. The diagnostic checks pause acknowledgement, the NCCL payload, the CUDA IPC buffer, the active weight in each native worker, and the first request on each replica. Each observation identifies its run, epoch, replica, and worker. The `rollout-receiver` example covers the adjacent request-only receipt format.

| Example | CI exit | Finding |
| --- | ---: | --- |
| Epoch 1 | 10 | Replica 1 did not confirm its pause before the sender could start |
| Epoch 2 | 10 | Replica 1 received NCCL data and skipped the IPC handoff |
| Epoch 3 | 0 | The stages and both fixed-prompt trajectories agree |
| Missing required observation | 20 | Collect the indicated field |
| Receipt copied across runs, epochs or workers | 2 | Use the matching capture |

The bundled receipt is synthetic. The adapter replays the original isolated device receipt only when its SHA-256 matches the archived result. The device probe covered one sampled BF16 tensor. Full checkpoints, optimizer updates, and production launcher behavior require separate observations.
