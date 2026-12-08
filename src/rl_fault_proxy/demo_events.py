"""Explicit synthetic online-event fixtures; no training is executed."""

from __future__ import annotations

import json
from pathlib import Path

from .contracts import ContractError
from .event_contracts import PROTOCOL, make_header
from .event_writer import EventWriter


def create_demo(path: Path, scenario: str = "healthy") -> dict:
    if scenario not in ("healthy", "late_nonfinite", "stale_policy"):
        raise ContractError("unsupported synthetic event scenario")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    mode = "L" if scenario == "late_nonfinite" else "S"
    exposure = 400 if mode == "L" else 4
    cases = [
        ("control", [{"metric": "trace_complete", "min": 1}, {"metric": "protocol_error_count", "max": 0},
                     {"metric": "failed_run_count", "max": 0}]),
        ("numeric", [{"metric": "train_nonfinite_count", "max": 0}]),
        ("version", [{"metric": "policy_version_error_count", "max": 0}]),
    ]
    manifest = {"schema_version": 1, "run_id": f"synthetic-events-{scenario}", "backend": "import",
                "model": {"id": "synthetic-online-model", "revision": "fixture-v1"},
                "proxy": {"id": "synthetic-online-proxy", "update_scope": "full_parameter", "transforms": [],
                          "mapping_id": "synthetic-online-mapping-v1"},
                "evaluation": {"dataset_id": "synthetic-events-v1", "split": "development",
                               "oracle_id": "synthetic-rule-v1", "checker_version": "v1"},
                "event_contract": {"protocol": PROTOCOL, "mode": mode,
                                   "expected_train_ranks": [0, 1],
                                   "expected_rollout_workers": ["rollout-0"],
                                   "initial_policy_version": "p0", "initial_optimizer_step": 0,
                                   "initial_state_id": "synthetic-state-0",
                                   "algorithm_id": "synthetic-grpo", "reward_id": "synthetic-rule-v1",
                                   "sampling_id": "synthetic-v1"},
                "cases": [{"id": name, "mode": mode, "requires_conditions": ["online_event_trace"],
                           "requires_capabilities": [], "min_exposure": {"optimizer_updates": exposure},
                           "checks": checks} for name, checks in cases] +
                         [{"id": "full-optimizer-unobserved", "mode": mode,
                           "requires_conditions": ["online_event_trace"],
                           "requires_capabilities": ["full_optimizer"], "min_exposure": {},
                           "checks": [{"metric": "train_grad_norm", "max": 10}]}]}
    manifest_path = path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    trace = path / "events.jsonl"
    header = make_header(manifest, mode=mode, origin="synthetic", expected_train_ranks=[0, 1],
                         expected_rollout_workers=["rollout-0"], initial_policy_version="p0",
                         initial_optimizer_step=0, initial_state_id="synthetic-state-0",
                         producer_revision="synthetic-fixture-v1", algorithm_id="synthetic-grpo",
                         reward_id="synthetic-rule-v1", sampling_id="synthetic-v1", mapping_valid=True)
    tick = iter(range(1000000))
    with EventWriter(trace, header, clock=lambda: next(tick) / 1000) as writer:
        successful = 300 if mode == "L" else 4
        for iteration in range(successful):
            from_version = f"p{iteration}"
            rollout_version = "p0" if scenario == "stale_policy" and iteration == 1 else from_version
            rollout_id = f"rollout-{iteration}"
            writer.emit("rollout", {"iteration": iteration, "rollout_id": rollout_id,
                                    "policy_version": rollout_version, "generated_tokens": 8,
                                    "sample_count": 2})
            writer.emit("reward", {"iteration": iteration, "rollout_id": rollout_id,
                                   "reward_id": "synthetic-rule-v1", "reward_count": 2,
                                   "mean_reward": 0.5 + iteration * 0.001})
            for rank in (0, 1):
                writer.emit("optimizer_step", {"iteration": iteration, "rollout_id": rollout_id,
                                               "rank": rank, "applied": True,
                                               "from_policy_version": from_version,
                                               "to_policy_version": f"p{iteration + 1}",
                                               "optimizer_step": iteration + 1,
                                               "nonfinite_count": 0,
                                               "measurements": {"grad_norm": 1, "policy_kl": .01}})
            writer.emit("weight_sync", {"iteration": iteration, "policy_version": f"p{iteration + 1}",
                                        "acknowledged_rollout_workers": ["rollout-0"]})
        if scenario == "late_nonfinite":
            iteration = successful
            rollout_id = f"rollout-{iteration}"
            writer.emit("rollout", {"iteration": iteration, "rollout_id": rollout_id,
                                    "policy_version": f"p{iteration}", "generated_tokens": 8,
                                    "sample_count": 2})
            writer.emit("reward", {"iteration": iteration, "rollout_id": rollout_id,
                                   "reward_id": "synthetic-rule-v1", "reward_count": 2,
                                   "mean_reward": 0.5 + iteration * 0.001})
            for rank in (0, 1):
                writer.emit("optimizer_step", {"iteration": iteration, "rollout_id": rollout_id,
                                               "rank": rank, "applied": False,
                                               "from_policy_version": f"p{iteration}",
                                               "to_policy_version": f"p{iteration}",
                                               "optimizer_step": iteration,
                                               "nonfinite_count": 1,
                                               "measurements": {"grad_norm": None, "policy_kl": .01}})
            writer.finish("failed", "synthetic nonfinite optimizer update")
    return {"manifest": manifest_path, "trace": trace}


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scenario", choices=("healthy", "late_nonfinite", "stale_policy"), default="healthy")
    args = parser.parse_args(argv)
    try:
        paths = create_demo(args.out, args.scenario)
    except (ContractError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("synthetic fixture only; no training or hardware execution")
    print(json.dumps({key: str(path) for key, path in paths.items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
