# Ascend synchronous GRPO launcher recovery

One Ascend 950DT ran the native verl synchronous GRPO launcher with Qwen3-0.6B, BF16 and TP1. The run saved checkpoint step 1, restored from it, and executed update 2. The [saved receipt](receipt.json) preserves the relationships among the redacted observations.

| Boundary | Recorded observation |
| --- | --- |
| Targeted abort | The control pair delivered 160 and 96 tokens. With a targeted abort, the target generated and delivered 3 tokens and the neighboring request delivered 96. |
| Engine resume and first ordinary request | The engine probe returned 4 tokens and 4 logprobs. The first ordinary request after recovery returned 32 tokens and 32 logprobs. |
| Worker loss | At update 2, the worker loss consumed 4 rows and 128 active tokens. One of the four consumed requests has a worker weight readback. The replay joins all four trajectories to their replies and checks for intervening publications through the last reply. |
| Weight publication | Both the restore and update-2 publications bound the publisher's expected digest, rank-0 post-load digest and first-request readback of one BF16 projection by publication ID. The sampled digest changed after update 2, and the next request used policy 2. |

The diagnostic replays the saved evidence on CPU. Its scope is one card, one sampled projection, and the recorded request boundaries. Full-model weight verification and live request admission are outside this replay's scope.

## Replay from an installed wheel

Run from the source distribution or repository root with the wheel installed.

```bash
rl-runcheck diagnose --format text --exit-policy ci resume-update examples/ascend-grpo-launcher/receipt.json
```

The archived receipt returns 0 and reports weight readback for 1 of 4 loss inputs. Removing the update-2 `publisher_expected` event returns 20 for missing evidence at `updated_publication`. Changing the sampled SHA-256 of the update-2 rank-0 `receiver_apply_returned` event returns 10 for a conflict at the same boundary. A conflicting readback on a later consumed request returns 10 at `worker_loss`. A publication after the first reply and before a later consumed reply also returns 10 at `worker_loss`.
