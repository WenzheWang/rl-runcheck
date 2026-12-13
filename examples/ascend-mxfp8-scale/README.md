# Ascend 950DT MXFP8 scale replay

An MXFP8 layer can have the expected E4M3 value bytes and still use an old UE8M0 scale. The experiment exercises vLLM-Ascend's actual MXFP8 linear load, reload and forward methods on one 950DT. It uses a deterministic synthetic weight, a fixed activation matrix and two updates. The weight multipliers are 2 and 4 relative to the initial weight. Exactly one factor of two separates successive versions.

The input has 16 rows and 256 input features. The weight has 128 output features, so each native matmul produces 2,048 values. The quantization group contains 32 elements. The probe explicitly selects the ND layout for this small dense layer.

| Update | Healthy output | Active value bytes with stale scale | Fault output | Maximum absolute output difference | Maximum relative difference | After scale refresh |
| --- | --- | --- | --- | ---: | ---: | --- |
| Initial weight × 2 | Equal to cold load | Match | Equal to the previous version | 3,104 | 50% | Equal to cold load |
| Initial weight × 4 | Equal to cold load | Match | Equal to the previous version | 6,208 | 50% | Equal to cold load |

The relative difference is the maximum elementwise absolute difference divided by the magnitude of the corresponding cold-load output. Both cold-load outputs also matched the BF16-rounded analytical results for the fixed synthetic input. The test used PyTorch 2.10.0 with torch_npu 2.10.0.post7. [Recorded hardware result](observed.json)

## Reproduce on the device

Use a 950DT runtime with the vLLM-Ascend MXFP8 linear method and torch_npu versions above. In an isolated container with one visible NPU, run from a writable directory:

```sh
python3 /path/to/rl-runcheck/examples/ascend-mxfp8-scale/capture.py
```

The script writes `mxfp8-result.json` after both replay arms pass. It runs native dynamic MX quantization and the vLLM-Ascend MXFP8 matmul and reload paths. The fault restores the previous execution scale after loading the intended weights. The independent reference is a freshly constructed instance of the same linear layer.

For a production rollout capture, bind the byte digests of the registered weight, live execution scale and fixed-input output to the same update and rank. The [derived-state contract](../../docs/architecture.md#audit-an-active-derived-buffer) consumes those observations. The single-device result above contains aggregate comparisons from one layer. The two-device result below includes distributed component evidence.

## Two physical ranks

A controlled TP2 row projection used one 950DT per rank. Rank 0 published each shard's values and scales over HCCL, and each rank ran native ND MXFP8 matmul on its fixed input partition. HCCL all-reduce combined the partial results. In both updates only TP1 used an old scale. The collector checked the transported tensors against independently constructed intended tensors in loader layout. It compared the worker's execution tensors against a separate cold load in the packed layout. TP0's local output stayed correct. TP1's local output reverted to its previous value and the combined output differed by up to 25.26% from cold load in each update. The maximum absolute errors were 3,104 and 6,208. Retransmitting the intended payload restored both local outputs and the combined output exactly.

Replay the [recorded rank receipts](tp2-native.json) on CPU:

```sh
python3 examples/ascend-mxfp8-scale/check_tp2.py examples/ascend-mxfp8-scale/tp2-native.json
```

This verifies archived comparisons from a distributed dense component. A vLLM server model, request policy spans and token logprobs are separate rollout evidence.
