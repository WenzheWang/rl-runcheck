# BF16 rollout worker receives a stale publication

A publisher can report a new policy version while sending bytes from the previous version. The rollout worker can then acknowledge a successful transfer and still score requests with stale weights. This case localizes the first mismatch by checking the actor's intended parameter, the payload selected for publication, and the BF16 parameter read back from the live worker.

A controlled experiment uses Qwen2.5-0.5B-Instruct on one NVIDIA A800. A Hugging Face actor replaces one BF16 `down_proj` weight with zeros to make the new policy observable. The vLLM worker runs in another process and receives weights through verl's bucketed CUDA IPC. The healthy branch publishes the new parameter. The fault branch publishes the old parameter for the same intended policy. The repair sends the correct parameter directly to the faulted worker. All branches score identical teacher-forced token positions with prefix caching disabled. Same-backend logprob changes provide impact evidence. Differences between the Hugging Face and vLLM forwards are recorded separately.

## Observed result

The digests below are twelve-character prefixes of the full BF16 SHA-256 values in the receipt. Each rollout scores the same five response token positions.

| Publication | Actor intent | Sent payload | Worker after scoring | Maximum rollout logprob shift from healthy |
| --- | --- | --- | --- | ---: |
| Healthy | `06f353d0cc11` | `06f353d0cc11` | `06f353d0cc11` | 0 |
| Fault | `06f353d0cc11` | `195f2fd5f3bc` | `195f2fd5f3bc` | 16.086735 |
| Repaired | `06f353d0cc11` | `06f353d0cc11` | `06f353d0cc11` | 0 |

The logprob of the first response token changes in the fault branch. All five scores match the healthy branch exactly after direct republish.

## Replay on CPU

With the current development wheel installed, use `rl-runcheck diagnose bf16-reload public-receipt.json --case fault` from this directory to locate the publication mismatch. The [CLI tutorial](../../docs/quickstart.md#replay-through-the-current-cli) also checks the healthy and repaired arms, and shows how to simulate a missing payload receipt.

Python 3.10 or later and the files in this directory are sufficient.

```bash
cd examples/bf16-rollout-reload
python3 check.py public-receipt.json --packet difference-packet.json
```

Expected output is `aligned_weight → stale_publication → aligned_weight` and a nonzero `max_abs_rollout_shift`. The CPU checks reject missing or inconsistent transition and score records. Verify the checkpoint and source digests separately. The worker process identifier in the public receipt has been replaced by a stable alias after checking that all branches used the same independent worker. `--packet` requires a new output path.

## Reproduce the device capture

Use a dedicated NVIDIA GPU with BF16 and CUDA IPC support, Linux x86-64, and Python 3.12. The A800 reproduction used PyTorch 2.11.0+cu129, vLLM 0.24.0+cu129, Transformers 5.9.0, and the public [verl v0.8.0 source](https://github.com/verl-project/verl/tree/7aed6b230776f963fa09509c10d9c3a767d1102c). Start from a compatible vLLM/CUDA environment following the [vLLM versioned installation guide](https://docs.vllm.ai/en/v0.24.0/getting_started/installation/gpu/). Ensure the verl runtime dependencies used by the rollout extension are available in that same environment. A different wheel, driver, or backend may change the logprob magnitudes.

```bash
revision=7ae557604adf67be50417f59c2c2f167def9a775
hf download Qwen/Qwen2.5-0.5B-Instruct --revision "$revision" --local-dir ./qwen-public
git clone --branch v0.8.0 --depth 1 https://github.com/verl-project/verl.git ./verl-public
test "$(git -C ./verl-public rev-parse HEAD)" = 7aed6b230776f963fa09509c10d9c3a767d1102c
export PYTHONPATH="$PWD/verl-public${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
CUDA_VISIBLE_DEVICES=0 python3 capture.py --model ./qwen-public --revision "$revision" --output fresh-receipt.json
python3 check.py fresh-receipt.json
```

The captured weight file must match the [Qwen checkpoint pointer](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors) SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`. The receipt records runtime versions and the source digests of the CUDA IPC sender and receiver. This is one TP=1 publication fault injection into a disposable worker. It covers neither an RL optimizer run nor native Ascend collection.

## Hand off to MindSpeed-Agent

Place the checked receipt and packet in the same evidence directory. Validate the packet using the existing entry in `true-on-policy-align` at verified [MindSpeed-Agent commit](https://gitcode.com/Ascend/MindSpeed-Agent/commit/1113015829df26d2473cd90fc2f3f4f30fa9f3c5).

```bash
python3 "$MINDSPEED_AGENT/skills/model-migration/rl/true-on-policy-align/scripts/validate_difference_packet.py" \
  --packet difference-packet.json
```

The packet records `boundary_kind=weight_reload` with the SHA-256 digests of the intended state, previous state, and observed post-transition state. In this fault CUDA IPC completed and the live worker readback matched the old payload before and after scoring. The first mismatch occurred at publication. This result belongs on the weight-sync axis of the state card. The existing prefill exactness and target-topology gates still apply.
