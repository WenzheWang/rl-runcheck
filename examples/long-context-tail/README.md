# Synthetic long-context tail check

This deterministic replay uses synthetic token IDs and selected-token logprobs to exercise the long-context comparison described by the pinned [MindSpeed-Agent source](https://gitcode.com/weixin_66783499/MindSpeed-Agent/tree/6ef4fb21f87100771ae950f53b07a1f01d5c578b/skills/rl-model-skills/alignment/train-inference-consistency). The bundled fixture has its own numerical limits. A model deployment needs thresholds calibrated on its actual runtime.

From the repository root, use Python 3.10 or later; there are no third-party dependencies:

```sh
python examples/long-context-tail/check.py
python examples/long-context-tail/check.py --emit-receipt fault > /tmp/long-context-fault.json
python examples/long-context-tail/check.py --receipt /tmp/long-context-fault.json
python -m unittest discover -s tests -p test_long_context_tail_case.py
```

The default command makes both receipts and checks that `healthy` passes while `fault` fails. `--emit-receipt` prints either full JSON receipt for independent inspection or replay; `--receipt` checks one saved JSON receipt. The script returns exit code 2 for invalid evidence and reports `status: fail` for a valid receipt whose numeric limit is exceeded. The report uses zero-based response indices and absolute selected-token **logprob** differences throughout.

## Receipt contract

The `long-context-tail/v1` receipt has 8,192 synthetic prompt IDs, 4,104 response IDs, a Boolean valid mask with exactly 4,096 scored response positions and eight masked padding positions, and an explicit `cp_owner_by_response_index` map. `rank_map` assigns four logical train shards to CP0/TP0, CP0/TP1, CP1/TP0, and CP1/TP1. Each valid response index belongs to one CP shard and has exactly one score in each TP copy. The checker requires equal TP copies before reconstructing one train score per position. Rollout has exactly one score per valid position. Every score carries its response index and token ID; missing, duplicate, mismatched, masked, nonfinite, or wrongly owned scores are rejected as evidence errors.

The healthy and fault receipts keep the same prompt IDs, response IDs, mask, CP map, rank map, train shards, and limits. The fault changes only the rollout logprob at the final valid response index, 4095. The checker reports token-weighted global mean absolute difference, global maximum, and mean and maximum within four consecutive 1,024-position response buckets. Both limits are `5e-7` logprob units. The fault's global mean stays below that limit while its tail maximum exceeds it; `first_max_violation_position` and `tail_max_violation_position` identify the violating token. This is why a small average alone does not clear the tail.

This local replay checks evidence alignment and threshold logic. Assess CP/TP communication, optimizer behavior, numerical agreement, memory and speed with observations from the actual target model and runtime.

## Physical CP2/TP2 validation

The included `capture_cptp.py` executed BF16 causal language-model forward on four NVIDIA A800 80GB PCIe GPUs (PyTorch 2.11.0+cu129, CUDA 12.9, Transformers 5.9.0). Use [Qwen2.5-0.5B-Instruct at revision `7ae5576`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), including `config.json` (SHA-256 `18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45`) and `model.safetensors` (SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`).

```sh
torchrun --standalone --nproc-per-node=4 examples/long-context-tail/capture_cptp.py \
  --model /path/to/Qwen2.5-0.5B-Instruct --out /tmp/cptp-result.json --query-chunk 256
```

Read `acceptance` in the result. The run builds 8,192 prompt IDs and 4,096 response IDs using the deterministic formula in the receipt. NCCL gathers K and V across the two context ranks and reduces attention, MLP and vocabulary shards across the two tensor ranks. Each of the four workers recorded 48 CP all-gathers and 97 TP all-reduces. The unsharded reference scores the same response token IDs with the same checkpoint. Both paths compute selected-token logprob before comparing individual response positions.

| Check | Mean absolute logprob error | Maximum absolute logprob error |
| --- | ---: | ---: |
| All 4,096 response tokens | 0.02981 | 0.27596 |
| Final 16 response tokens | 0.02949 | 0.11760 |
| Final 16 after adding +0.5 to those scores | 0.49758 | 0.54907 |

The physical run met the prespecified 0.05 mean and 0.30 maximum limits. The injected tail shift exceeded the maximum even though the whole-response mean stayed below 0.05. This case covers physical CP and TP collectives for one teacher-forced forward. Engine-native CP, generation, optimizer updates, performance, and naturally occurring failures need their own evidence.
