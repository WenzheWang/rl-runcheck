# Reproducible cases

Start with the [BF16 publication replay](quickstart.md#replay-the-bf16-fault-and-repair) for recorded healthy, fault, and repaired outcomes. The linked replays read saved evidence on CPU. Device reproduction requires the runtime and inputs listed in each case.

| What you want to check | Case and evidence | Expected result |
| --- | --- | --- |
| The worker reports a successful update but serves older weights | [BF16 stale publication](../examples/bf16-rollout-reload/README.md). Controlled Qwen2.5-0.5B-Instruct experiment on one A800. | The intended parameter differs from the sent payload. The worker matches the sent bytes. Republishing the correct parameter restores all five fixed-token rollout scores. |
| The sent shard, active weight, or first request can be stale independently | [Ascend TP2 NPU IPC](../examples/ascend-tp2-weight-update/README.md). Controlled BF16 Qwen2 canary on two 950DT devices. | Separate a sender fault, a skipped worker load, and a stale engine request version. Complete the replay with the healthy, repaired, missing-rank, and mixed-update controls. |
| A KDA forward can still use old derived weights after the source changes | [Kimi K3 KDA component on 950DT](kimi-k3-kda-derived.md). Generated parameters and a fixed input on one device. | Replay a source weight at B with a packed tensor still at A. The repaired capture agrees with cold B at the source, packed buffer and output. |
| The receiver acknowledges a bucket without loading it | [AutoRLBench two-bucket case](../examples/autorlbench-bucket-sync/README.md). Upstream receiver defect reproduced with synthetic BF16 tensors and real CUDA IPC on A800. | Two buckets are acknowledged, one is loaded. The repaired receiver loads both. |
| Worker weights agree but actor and rollout logprobs differ | [Qwen3 fixed-token comparison](../examples/qwen3-fixed-token-ablation/README.md). Saved A800 execution and controlled changes on the same trajectory. | Locate the first monitored difference and recompute the effects of the projection and RMSNorm interventions. |
| A long-context score could be assigned to the wrong position | [Physical CP2/TP2 comparison](../examples/long-context-tail/README.md#physical-cp2tp2-validation). BF16 Qwen2.5-0.5B-Instruct on four A800s. | Merge CP-owned positions and compare all 4,096 response logprobs with the unsharded reference. |
| A zero-count expert rank might be missing from the receipt | [Empty EP rank fixture](../examples/empty-ep-rank/README.md). Synthetic healthy and fault pair. | Distinguish a reported zero-count rank from an absent observation. |
| A diffusion LoRA change should reach a later rollout | [FlowGRPO LoRA fixture](../examples/diffusion-lora-reload/README.md). Editable synthetic trace. | Follow sampled LoRA B from the optimizer update through CUDA IPC and later rollout evidence. |

## Compare troubleshooting strategies

Use a new fault with a healthy or repaired control, a reproducible starting point, and independent ground truth. Freeze the time and device budget before running the original workflow, RunCheck diagnosis, and RunCheck with strategy reuse. Record the first probe, first correct localization time, incorrect or missed diagnoses, and all parent job allocations including failures and retries. The cases above are available to developers. Independent held-out results for strategy reuse are pending. [Scoring contract](replay-acceptance.md#time-an-independent-comparison) · [Contribute a case](../CONTRIBUTING.md#contribute-a-reproducible-fault)
