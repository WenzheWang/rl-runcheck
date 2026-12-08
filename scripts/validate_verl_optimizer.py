#!/usr/bin/env python3
"""Validate the pinned verl optimizer method with real local PyTorch updates."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import MethodType, SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def tensor_hash(module) -> str:
    h = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        data = tensor.detach().cpu().contiguous()
        h.update(name.encode() + b"\0")
        h.update(str(data.dtype).encode() + b"\0")
        h.update(json.dumps(list(data.shape)).encode() + b"\0")
        h.update(data.numpy().tobytes())
    return h.hexdigest()


def extract_method(source: str, namespace: dict):
    tree = ast.parse(source)
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FSDPEngine"]
    if len(classes) != 1:
        raise RuntimeError("expected exactly one FSDPEngine class")
    methods = [node for node in classes[0].body if isinstance(node, ast.FunctionDef) and node.name == "optimizer_step"]
    if len(methods) != 1:
        raise RuntimeError("expected exactly one optimizer_step method")
    method = methods[0]
    if method.decorator_list:
        raise RuntimeError("optimizer_step decorators are unsupported")
    code = compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                   "<verified-verl-optimizer-step>", "exec")
    local = {}
    exec(code, namespace, local)
    return local["optimizer_step"]


def source_identity() -> dict:
    files = sorted([*ROOT.glob("src/rl_fault_proxy/*.py"), Path(__file__).resolve()])
    return {str(path.relative_to(ROOT)): digest(path.read_bytes()) for path in files}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    import torch
    from torch import nn
    from rl_fault_proxy.verl_patch import SOURCE_PATH, SOURCE_SHA256, render_patch
    from rl_fault_proxy.contracts import ContractError

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)

    # Verify full source bytes before compiling the one inspected upstream method.
    diff, patched, receipt = render_patch(args.source_root)
    source_file = args.source_root / receipt["source_path"]
    original_bytes = source_file.read_bytes()
    if digest(original_bytes) != SOURCE_SHA256 or receipt["source_sha256"] != SOURCE_SHA256:
        raise RuntimeError("verified source changed during validation")
    original = original_bytes.decode("utf-8")

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:
        from torch.distributed._composable.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor

    def unsupported_fsdp2(*_args, **_kwargs):
        raise RuntimeError("FSDP2 collective branch is outside this validation")

    namespace = {"torch": torch, "os": os, "FSDP": FSDP, "FSDPModule": FSDPModule,
                 "DTensor": DTensor, "fsdp2_clip_grad_norm_": unsupported_fsdp2}
    baseline_method = extract_method(original, namespace)
    patched_method = extract_method(patched, namespace)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "capture.patch").write_text(diff, encoding="utf-8")
    write_json(out / "patch-receipt.json", receipt)

    # Negative guard uses a private copy. The caller's checkout is never edited.
    bad_root = out / "bad-source"
    bad_file = bad_root / SOURCE_PATH
    bad_file.parent.mkdir(parents=True)
    shutil.copyfile(source_file, bad_file)
    with bad_file.open("ab") as stream:
        stream.write(b"\n")
    try:
        render_patch(bad_root)
    except ContractError:
        negative_guard = "rejected_modified_source"
    else:
        raise RuntimeError("modified source unexpectedly passed SHA guard")

    def run_case(name: str, method, *, capture: bool, scaled: bool = False,
                 fault: str | None = None) -> dict:
        torch.manual_seed(17)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(17)
        module = nn.Linear(3, 2).to(device)
        optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler(device.type, enabled=True) if scaled else None
        engine = SimpleNamespace(module=module, optimizer=optimizer,
                                 optimizer_config=SimpleNamespace(clip_grad=1.0),
                                 scaler=scaler, _qat_enabled=False)
        engine.optimizer_step = MethodType(method, engine)
        x = torch.tensor([[1.0, 2.0, -1.0], [-0.5, 1.0, 0.3]], device=device)
        target = torch.tensor([[0.4, -0.2], [0.1, 0.6]], device=device)
        loss = nn.functional.mse_loss(module(x), target)
        if scaler is None:
            loss.backward()
        else:
            scaler.scale(loss).backward()
        if fault:
            with torch.no_grad():
                next(module.parameters()).grad.view(-1)[0] = float(fault)
        before = tensor_hash(module)
        case_dir = out / name
        case_dir.mkdir()
        old_dir = os.environ.get("RL_FAULT_PROXY_CAPTURE_DIR")
        old_id = os.environ.get("RL_FAULT_PROXY_RUN_ID")
        try:
            if capture:
                os.environ["RL_FAULT_PROXY_CAPTURE_DIR"] = str(case_dir)
                os.environ["RL_FAULT_PROXY_RUN_ID"] = name + "-" + uuid.uuid4().hex
            else:
                os.environ.pop("RL_FAULT_PROXY_CAPTURE_DIR", None)
                os.environ.pop("RL_FAULT_PROXY_RUN_ID", None)
            norm = engine.optimizer_step()
        finally:
            for key, prior in (("RL_FAULT_PROXY_CAPTURE_DIR", old_dir),
                               ("RL_FAULT_PROXY_RUN_ID", old_id)):
                if prior is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = prior
        after = tensor_hash(module)
        files = list(case_dir.glob("*.jsonl"))
        if capture:
            if len(files) != 1:
                raise RuntimeError(f"{name}: expected one capture file, found {len(files)}")
            records = [json.loads(line) for line in files[0].read_text().splitlines()]
            if len(records) != 1 or records[0]["protocol"] != "verl-gradient/v1" or records[0]["phase"] != "unscaled_pre_clip" or records[0]["seq"] != 0:
                raise RuntimeError(f"{name}: invalid capture record")
            health = records[0]["health"]
        else:
            if files:
                raise RuntimeError(f"{name}: disabled capture wrote a record")
            health = None
        if fault is None and (before == after or (health is not None and
                                                  (health["nonfinite_count"] != 0 or health["element_count"] <= 0
                                                   or health["missing_tensor_count"] != 0))):
            raise RuntimeError(f"{name}: healthy optimizer update failed")
        if fault is not None and (before != after or health is None or health["nonfinite_count"] <= 0):
            raise RuntimeError(f"{name}: nonfinite gradient did not block update or capture")
        return {"before_sha256": before, "after_sha256": after,
                "changed": before != after, "grad_norm_finite": math.isfinite(norm),
                "grad_norm": float(norm) if math.isfinite(norm) else None,
                "health": health, "capture_file": str(files[0].relative_to(out)) if files else None,
                "scaler": scaled, "fault": fault}

    cases = {
        "baseline_healthy": run_case("baseline_healthy", baseline_method, capture=False),
        "patched_disabled_healthy": run_case("patched_disabled_healthy", patched_method, capture=False),
        "patched_enabled_healthy": run_case("patched_enabled_healthy", patched_method, capture=True),
        "patched_enabled_inf": run_case("patched_enabled_inf", patched_method, capture=True, fault="inf"),
        "patched_enabled_nan": run_case("patched_enabled_nan", patched_method, capture=True, fault="nan"),
        "patched_scaled_healthy": run_case("patched_scaled_healthy", patched_method, capture=True, scaled=True),
        "baseline_scaled_healthy": run_case("baseline_scaled_healthy", baseline_method, capture=False, scaled=True),
        "patched_scaled_inf": run_case("patched_scaled_inf", patched_method, capture=True, scaled=True, fault="inf"),
    }
    reference = cases["baseline_healthy"]
    for name in ("patched_disabled_healthy", "patched_enabled_healthy"):
        if (cases[name]["before_sha256"], cases[name]["after_sha256"]) != (reference["before_sha256"], reference["after_sha256"]):
            raise RuntimeError(f"{name}: observational patch changed the finite update")
    if cases["baseline_scaled_healthy"]["after_sha256"] != cases["patched_scaled_healthy"]["after_sha256"]:
        raise RuntimeError("observational patch changed the scaled finite update")
    write_json(out / "source-identity.json", source_identity())
    summary = {"status": "verified", "device_requested": args.device, "device_actual": str(device),
               "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "torch_version": str(torch.__version__), "torch_cuda_version": torch.version.cuda,
               "source_sha256": receipt["source_sha256"], "patched_sha256": receipt["patched_sha256"],
               "script_sha256": digest(Path(__file__).read_bytes()), "negative_guard": negative_guard,
               "cases": cases,
               "scope": "isolated hash-verified upstream optimizer method with real PyTorch Linear, SGD and GradScaler; no verl import, full engine, FSDP collective, LLM, A5, applied-event or sync ACK proof"}
    write_json(out / "summary.json", summary)
    print(json.dumps({"status": summary["status"], "out": str(out), "cases": list(cases)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
