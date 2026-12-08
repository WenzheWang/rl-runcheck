"""Optional PyTorch observations for explicitly selected floating tensors."""

from __future__ import annotations

from .contracts import ContractError


def summarize_tensors(named_tensors: dict) -> dict:
    """Count finite-value health in caller-selected tensor observations.

    This summarizes only the supplied tensors; it does not establish coverage of
    every rank, the backbone, or optimizer updates. Callers must separately
    require ``missing_tensor_count == 0`` and ``element_count >= 1`` when those
    are needed to accept evidence. Missing observations remain missing, never
    become zero tensors. The returned integer counters are JSON-safe even when
    input tensors contain NaN or infinity.
    """
    try:
        import torch
    except ImportError as exc:
        raise ContractError("PyTorch is required for tensor observations") from exc

    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        DTensor = ()

    if not isinstance(named_tensors, dict) or not named_tensors:
        raise ContractError("named_tensors must be a nonempty dict")

    for name, tensor in named_tensors.items():
        if not isinstance(name, str) or not name.strip():
            raise ContractError("tensor observation names must be nonempty strings")
        if tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor):
            raise ContractError(f"{name}: expected a torch.Tensor or None")
        if isinstance(tensor, DTensor):
            raise ContractError(f"{name}: localize DTensor explicitly before observation")
        if tensor.is_meta or tensor.layout != torch.strided:
            raise ContractError(f"{name}: meta or non-dense tensor unsupported")
        if not tensor.is_floating_point():
            raise ContractError(f"{name}: expected floating-point tensor")

    tensor_count = element_count = missing_tensor_count = nonfinite_count = 0
    with torch.no_grad():
        for tensor in named_tensors.values():
            if tensor is None:
                missing_tensor_count += 1
                continue
            tensor_count += 1
            element_count += tensor.numel()
            nonfinite_count += int((~torch.isfinite(tensor.detach())).sum().item())

    return {
        "tensor_count": tensor_count,
        "element_count": element_count,
        "missing_tensor_count": missing_tensor_count,
        "nonfinite_count": nonfinite_count,
    }
