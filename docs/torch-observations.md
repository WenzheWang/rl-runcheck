# Training tensor observations and a minimal closed-loop check

`rl_fault_proxy.torch_observations.summarize_tensors` checks the floating-point tensors explicitly selected by the collector before serialization. It returns four integer counts: tensor_count, element_count, missing_tensor_count, and nonfinite_count. The module imports PyTorch only when the function is called, keeping the core dependency set limited to the standard library.

```python
from rl_fault_proxy.torch_observations import summarize_tensors

health = summarize_tensors({name: p.grad for name, p in actor.named_parameters()
                           if p.requires_grad})
```

Capture after backward and gradient communication complete and before gradients are cleared. Record the position relative to gradient scaling, clipping, and optimizer.step alongside the configuration. Reading the counts waits for the corresponding tensor computations and incurs overhead. Hook registration, collectives, and update decisions remain with the caller.

Explicitly select the local shard of each DTensor before passing it in. The function rejects a DTensor directly to avoid implicit distributed operations. Record the sharding and replication semantics of each rank separately.

Healthy evidence requires missing_tensor_count to be 0, element_count to be at least 1, and nonfinite_count to be 0. A zero nonfinite count alone is insufficient when all tensors are missing or empty. Conditional branches, frozen parameters, and inactive experts may legitimately have no gradients. Interpret None against the expected tensor set before assigning a cause.

For log imports, write the counts to the existing metrics and map them with import-verl. For online events, place nonfinite_count in the dedicated optimizer_step field and the other counts in measurements. Obtain applied, policy identity, and the synchronization ACK from actual runtime state. The function covers the tensors supplied by the caller. Full-model coverage, optimizer state, and other ranks require separate evidence.

## Runnable PyTorch functional check

`scripts/validate_torch_loop.py` uses a tiny randomly initialized single-token policy to execute sampling, rule-based rewards, REINFORCE backward, an SGD update, and parameter copying to the rollout model. Each iteration fingerprints the model state and checks that the update and copy changed it. The check covers the observation interface and event flow. End-to-end verl integration, pretrained model convergence, long-horizon RL, performance, and A5 require separate validation.

```bash
PYTHONPATH=src python scripts/validate_torch_loop.py --device cpu --steps 5 --out artifacts/torch-cpu-healthy
PYTHONPATH=src python scripts/validate_torch_loop.py --device cuda --steps 5 --out artifacts/torch-cuda-healthy
PYTHONPATH=src python scripts/validate_torch_loop.py --device cuda --steps 5 --inject-nonfinite-at 3 --out artifacts/torch-cuda-injected
```

The CUDA command requires an available GPU and exits if CUDA is unavailable. The injection command deliberately corrupts one gradient and stops before the update to exercise fault detection. This is an injected fault. The healthy case retains the full optimizer coverage gap, and its conclusions apply to the small policy tested.

Use independent scheduler allocations on the cluster. Run contract regressions on the dedicated CPU partition and CUDA checks after obtaining a GPU allocation. Retain the input source fingerprint, environment, scheduler job ID, raw events, and report. Record pending checks as pending.
