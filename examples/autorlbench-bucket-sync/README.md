# AutoRLBench CUDA IPC bucket load

This case checks a rollout worker that acknowledges two batches of weights but leaves the first parameter unchanged. It isolates the receiver fault from [AutoRLBench's FSDP2 bucketed weight sync task](https://github.com/Thinking-Space/AutoRLBench/tree/afbeca71dcb55b040d0d11e96bd146b985cafb89/tasks/infrastructure/verl_fsdp_bucketed_weight_sync). The upstream receiver calls the model-load callback only after leaving the receive loop. The callback then sees the last bucket. The published receiver patch calls it inside the loop, before allowing the sender to reuse the buffer.

The probe exercises the pinned sender and receiver in two processes sharing one GPU via CUDA IPC. Each arm starts from the same worker bytes and sends the same two synthetic BF16 tensors. A tensor is 768 KiB and the sender has a 1 MiB buffer, forcing two nonempty buckets. The sender hashes bytes in its actual buffer and records each acknowledgement. The receiver's callback copies weights to a separate live tensor, and the probe reads that tensor after the update.

| Arm | Receiver | Acknowledged buckets | Applied buckets | First discrepancy |
| --- | --- | ---: | ---: | --- |
| Healthy | Published receiver fix | 2 | 2 | None |
| Fault | Original AutoRLBench receiver | 2 | 1 | Worker load. The first parameter retains its old bytes. |
| Repaired | Published receiver fix | 2 | 2 | None |

The case covers the weight-load boundary. It uses synthetic parameters and no serving requests. The benchmark's separate optimizer bug, 45-step Countdown run and reward outcome are outside this probe. This public case is part of development regression, outside private held-out evaluations.

## Replay the observed result on CPU

Activate the environment with the [installed wheel](../../docs/quickstart.md#replay-through-the-current-cli) and run from the matching source root.

```sh
python -I examples/autorlbench-bucket-sync/check.py \
  examples/autorlbench-bucket-sync/receipt.json
```

Expect `verified` for the three-arm comparison and `worker` only for the fault arm. The checker requires the same initial worker data and acknowledged wire bytes across arms. An omitted acknowledgment or missing byte readback cannot establish the dropped-bucket diagnosis.

## Reproduce on one CUDA device

Use a CUDA-enabled Python environment with PyTorch, PyZMQ and verl's `get_torch_device` and `ensure_async_iterator` helpers. The included receipt records the PyTorch, CUDA build and PyZMQ versions from the A800 test. The pinned transport source and patch remain in AutoRLBench. Obtain them under that project's Apache-2.0 license.

```sh
case_dir="$PWD/examples/autorlbench-bucket-sync"
work=$(mktemp -d)
base=https://raw.githubusercontent.com/Thinking-Space/AutoRLBench/afbeca71dcb55b040d0d11e96bd146b985cafb89/tasks/infrastructure/verl_fsdp_bucketed_weight_sync
relative=verl/workers/rollout/vllm_rollout/bucketed_weight_transfer.py
mkdir -p "$work/${relative%/*}"
curl -fsSL "$base/workspace/$relative" -o "$work/defective.py"
curl -fsSL "$base/evaluations/solution/oracle/fix.diff" -o "$work/fix.diff"
cp "$work/defective.py" "$work/$relative"
sed -n '/^--- a\/verl\/workers\/rollout/,$p' "$work/fix.diff" > "$work/receiver.patch"
patch -d "$work" -p1 < "$work/receiver.patch"
CUDA_VISIBLE_DEVICES=0 python "$case_dir/capture.py" \
  "$work/defective.py" "$work/$relative" --output "$work/receipt.json"
PYTHONPATH=src python "$case_dir/check.py" "$work/receipt.json"
```

The capture refuses a source file whose SHA-256 differs from the expected original or repaired file. The health and repair runs start independently. Both use the same upstream fix while the fault run keeps the receiver byte-for-byte as published.
