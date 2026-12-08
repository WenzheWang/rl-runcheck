#!/usr/bin/env python3
"""Tiny real PyTorch one-token policy RL functional smoke, not a model benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def source_identity() -> dict:
    files = sorted([*ROOT.glob("src/**/*.py"), Path(__file__).resolve()])
    records = [{"path": str(p.relative_to(ROOT)), "sha256": sha(p.read_bytes())} for p in files]
    return {"sha256": sha(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()),
            "files": records}


def tensor_sha(named_tensors) -> str:
    h = hashlib.sha256()
    for name, value in sorted(named_tensors):
        item = value.detach().cpu().contiguous()
        h.update(name.encode() + b"\0")
        h.update(str(item.dtype).encode() + b"\0")
        h.update(json.dumps(list(item.shape)).encode() + b"\0")
        h.update(item.numpy().tobytes())
    return h.hexdigest()


def run_new_path(path: Path) -> Path:
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--inject-nonfinite-at", type=int)
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= 20:
        parser.error("--steps must be in 1..20")
    if args.inject_nonfinite_at is not None and not 1 <= args.inject_nonfinite_at <= args.steps:
        parser.error("--inject-nonfinite-at must be within 1..steps")

    import torch
    from torch import nn
    from torch.distributions import Categorical
    from rl_fault_proxy.torch_observations import summarize_tensors
    from rl_fault_proxy.event_contracts import PROTOCOL, make_header
    from rl_fault_proxy.event_writer import EventWriter
    from rl_fault_proxy.online_events import import_event_trace
    from rl_fault_proxy.checks import assess
    from rl_fault_proxy.planner import make_plan
    from rl_fault_proxy.report import render_markdown
    from rl_fault_proxy.verification import verify_events

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    torch.manual_seed(17)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(17)
    actor = nn.Sequential(nn.Embedding(4, 8), nn.Flatten(), nn.Linear(8, 4)).to(device)
    rollout = nn.Sequential(nn.Embedding(4, 8), nn.Flatten(), nn.Linear(8, 4)).to(device)
    rollout.load_state_dict(actor.state_dict())
    optimizer = torch.optim.SGD(actor.parameters(), lr=0.05)
    initial = tensor_sha(actor.state_dict().items())
    if tensor_sha(rollout.state_dict().items()) != initial:
        raise RuntimeError("initial rollout weight copy differs")

    out = run_new_path(args.out)
    identity = source_identity()
    save(out / "source-identity.json", identity)
    run_id = f"torch-loop-{uuid.uuid4().hex}"
    algorithm = "toy-one-token-reinforce-sgd-v1"
    reward_id = "token-zero-v1"
    sampling_id = "categorical-64-bos-v1"
    execution = {"protocol": PROTOCOL, "mode": "S", "expected_train_ranks": [0],
                 "expected_rollout_workers": ["local-rollout"], "initial_policy_version": initial,
                 "initial_optimizer_step": 0, "initial_state_id": initial, "algorithm_id": algorithm,
                 "reward_id": reward_id, "sampling_id": sampling_id}
    control = [{"metric": "trace_complete", "min": 1}, {"metric": "protocol_error_count", "max": 0},
               {"metric": "failed_run_count", "max": 0}]
    numeric = [{"metric": "train_nonfinite_count", "max": 0},
               {"metric": "train_missing_tensor_count", "max": 0},
               {"metric": "train_element_count", "min": 1}]
    cases = [("control", control), ("numeric", numeric),
             ("version", [{"metric": "policy_version_error_count", "max": 0}])]
    manifest = {"schema_version": 1, "run_id": run_id, "backend": "import",
                "model": {"id": "torch-tiny-one-token-policy", "revision": initial},
                "proxy": {"id": "torch-toy-policy", "update_scope": "full_parameter", "transforms": [],
                          "mapping_id": "toy-direct-parameter-copy-v1"},
                "evaluation": {"dataset_id": "64-bos-tokens-v1", "split": "development",
                               "oracle_id": reward_id, "checker_version": "v1"},
                "event_contract": execution,
                "cases": [{"id": name, "mode": "S", "requires_conditions": ["online_event_trace"],
                           "requires_capabilities": [], "min_exposure": {"optimizer_updates": args.steps},
                           "checks": checks} for name, checks in cases] +
                         [{"id": "full-optimizer-unobserved", "mode": "S",
                           "requires_conditions": ["online_event_trace"],
                           "requires_capabilities": ["full_optimizer"], "min_exposure": {},
                           "checks": [{"metric": "train_nonfinite_count", "max": 0}]}]}
    save(out / "manifest.json", manifest)
    save(out / "run-identity.json", {"device_requested": args.device, "device_actual": str(device),
                                    "torch_version": str(torch.__version__),
                                    "torch_cuda_version": torch.version.cuda, "seed": 17,
                                    "script_sha256": sha(Path(__file__).read_bytes()),
                                    "source_identity_sha256": identity["sha256"],
                                    "scope": "tiny PyTorch token-policy functional execution; no verl, A5, pretrained model, convergence, performance, or full optimizer proof"})
    header = make_header(manifest, mode="S", origin="imported", expected_train_ranks=[0],
                         expected_rollout_workers=["local-rollout"], initial_policy_version=initial,
                         initial_optimizer_step=0, initial_state_id=initial,
                         producer_revision=identity["sha256"], algorithm_id=algorithm,
                         reward_id=reward_id, sampling_id=sampling_id, mapping_valid=True)
    progress = []
    updates = 0
    injected = args.inject_nonfinite_at is not None
    with EventWriter(out / "events.jsonl", header) as writer:
        for iteration in range(args.steps):
            before = tensor_sha(actor.state_dict().items())
            if tensor_sha(rollout.state_dict().items()) != before:
                raise RuntimeError("rollout weights stale before sampling")
            tokens = torch.zeros((64, 1), dtype=torch.long, device=device)
            with torch.no_grad():
                sampled = Categorical(logits=rollout(tokens)).sample()
            reward = (sampled == 0).float()
            rollout_id = f"rollout-{iteration}"
            writer.emit("rollout", {"iteration": iteration, "rollout_id": rollout_id,
                                    "policy_version": before, "generated_tokens": 64, "sample_count": 64})
            writer.emit("reward", {"iteration": iteration, "rollout_id": rollout_id,
                                   "reward_id": reward_id, "reward_count": 64,
                                   "mean_reward": float(reward.mean().item())})
            optimizer.zero_grad(set_to_none=True)
            loss = -(Categorical(logits=actor(tokens)).log_prob(sampled) * reward.detach()).mean()
            loss.backward()
            fault_here = args.inject_nonfinite_at == iteration + 1
            if fault_here:
                with torch.no_grad():
                    next(actor.parameters()).grad.view(-1)[0] = float("nan")
            observation = summarize_tensors({name: param.grad for name, param in actor.named_parameters()})
            observation = {key: int(observation[key]) for key in
                           ("tensor_count", "element_count", "missing_tensor_count", "nonfinite_count")}
            applied = (observation["nonfinite_count"] == 0 and observation["missing_tensor_count"] == 0
                       and observation["element_count"] > 0)
            if applied:
                optimizer.step()
                updates += 1
            after = tensor_sha(actor.state_dict().items())
            if applied and after == before:
                raise RuntimeError("optimizer step reported applied but full state did not change")
            if not applied and after != before:
                raise RuntimeError("unapplied optimizer step changed full state")
            writer.emit("optimizer_step", {"iteration": iteration, "rollout_id": rollout_id, "rank": 0,
                                           "applied": applied, "from_policy_version": before,
                                           "to_policy_version": after, "optimizer_step": updates,
                                           "nonfinite_count": observation["nonfinite_count"],
                                           "measurements": {key: value for key, value in observation.items()
                                                            if key != "nonfinite_count"}})
            progress.append({"iteration": iteration, "sampled_token_sha256": tensor_sha([("sampled", sampled)]),
                             "loss": float(loss.detach().item()), "reward_mean": float(reward.mean().item()),
                             "from_state_sha256": before, "to_state_sha256": after,
                             "optimizer_step": updates, "applied": applied,
                             "fault_injected": fault_here, "fault_type": "gradient_nan" if fault_here else None,
                             "gradients": observation})
            if not applied:
                writer.finish("failed", "nonfinite or missing gradient; optimizer update withheld")
                break
            rollout.load_state_dict(actor.state_dict())
            if tensor_sha(rollout.state_dict().items()) != after:
                raise RuntimeError("rollout weight sync failed")
            writer.emit("weight_sync", {"iteration": iteration, "policy_version": after,
                                        "acknowledged_rollout_workers": ["local-rollout"]})
    save(out / "progress.json", {"steps": progress})
    evidence, receipt = import_event_trace(manifest, out / "events.jsonl")
    report = assess(manifest, evidence)
    save(out / "plan.json", make_plan(manifest))
    save(out / "evidence.json", evidence)
    save(out / "report.json", report)
    save(out / "events-receipt.json", receipt)
    (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
    verified = verify_events(out, out / "events.jsonl")
    wanted = "anomaly" if injected else "uncovered"
    verdicts = {item["id"]: item["verdict"] for item in report["cases"]}
    if report["overall"] != wanted or verdicts["full-optimizer-unobserved"] != "uncovered":
        raise RuntimeError(f"unexpected report verdicts: {report['overall']}, {verdicts}")
    if injected and (not progress[-1]["fault_injected"] or progress[-1]["applied"] or
                     verdicts["numeric"] != "anomaly"):
        raise RuntimeError("injected gradient fault was not detected")
    if not injected and (updates != args.steps or any(not item["applied"] for item in progress)):
        raise RuntimeError("healthy steps were not all applied")
    summary = {"status": "verified", "fault_injected": injected, "origin": "imported",
               "overall": report["overall"], "case_verdicts": verdicts, "optimizer_updates": updates,
               "requested_steps": args.steps, "bundle_verification": verified,
               "scope": "tiny PyTorch one-token policy functional smoke only"}
    save(out / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
