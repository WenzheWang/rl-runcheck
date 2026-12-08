# Modeling the first real faults

Use this catalog to plan integrations and observations. One fault may need multiple modes. Report coverage only for trigger conditions exercised in the run.

| Symptom | Preferred mode | Preserve or capture | Conditions a proxy may lose |
|---|---|---|---|
| Different logprobs or gradients on the same tokens | F | Tokens, masks, weights, dtype, operator path and comparison oracle | Sparse or hybrid attention, long-context boundaries, quantized kernels |
| Rollout reads stale weights after an update | S, and R if needed | Training and rollout versions, sync events and rank completeness | Multi-process synchronization, caches and async timing |
| Expert communication or capacity boundary fails | R + F | Routing distribution, top-k, EP topology, grouping and token capacity | Too few experts, a single GPU or low load |
| Optimizer or numerical state deteriorates over time | L, and F with state replay if needed | Backbone updates, optimizer moments, scheduler, gradients and valid training history | LoRA-only updates, optimizer resets and a restart from SFT |
| Memory grows or restart and restoration fail | R, then S/L after restore | Allocations and frees, durable saves, recovered state and resource events | Very short runs, different lifetimes and incomplete checkpoint state |
| Online data or reward feedback collapses the policy | L | Sampling, reward configuration, policy history, data distribution and healthy control | Fixed trajectories, distillation that changes behavior and simplified datasets |

Collectors should keep source artifacts and record finite counts such as `nonfinite_count` for NaN/Inf, checked with `max=0`. The v1 scalar bounds are user-configured. They do not compare tensors or determine convergence automatically.

For every real case, define the trigger, observable evidence and independent oracle before choosing retained layers, experts, quantization or LoRA. Mark proxies that lose the trigger as uncovered. Report generalization only after testing independent failures and models.
