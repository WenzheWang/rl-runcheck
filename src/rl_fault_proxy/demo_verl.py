"""Generate synthetic verl FileLogger-shaped data; no framework is executed."""

from __future__ import annotations

import json
from pathlib import Path

from .contracts import ContractError, canonical_hash

SCENARIOS = ("healthy", "late_gradient", "null_gradient", "damaged_suffix")


def create_demo(path: Path, scenario: str = "healthy") -> dict:
    if scenario not in SCENARIOS:
        raise ContractError("unsupported synthetic verl scenario")
    mode = "L" if scenario == "late_gradient" else "S"
    checks = [
        ("log-prefix", [{"metric": "source_prefix_valid", "min": 1}]),
        ("gradient", [{"metric": "grad_norm", "max": 10}, {"metric": "source_prefix_valid", "min": 1}]),
        ("reward", [{"metric": "reward_mean", "min": 0, "max": 2}, {"metric": "source_prefix_valid", "min": 1}]),
    ]
    manifest = {"schema_version": 1, "run_id": f"synthetic-verl-{scenario}", "backend": "import",
                "model": {"id": "synthetic-model", "revision": "fixture-v1"},
                "proxy": {"id": "synthetic-proxy", "update_scope": "full_parameter", "transforms": [],
                          "mapping_id": "synthetic-mapping-v1"},
                "evaluation": {"dataset_id": "synthetic-verl-v1", "split": "development",
                               "oracle_id": "synthetic-rule-v1", "checker_version": "v1"},
                "cases": [{"id": name, "mode": mode, "requires_conditions": ["verl_file_metrics"],
                           "requires_capabilities": ["aggregate_scalar_metrics"], "min_exposure": {},
                           "checks": values} for name, values in checks]}
    manifest["cases"] += [
        {"id": "online-cycle-unobserved", "mode": mode, "requires_conditions": ["observed_online_cycle"],
         "requires_capabilities": ["weight_sync_event"], "min_exposure": {},
         "checks": [{"metric": "reward_mean", "min": 0}]},
        {"id": "optimizer-budget-unobserved", "mode": mode, "requires_conditions": ["verl_file_metrics"],
         "requires_capabilities": ["aggregate_scalar_metrics"], "min_exposure": {"optimizer_updates": 400},
         "checks": [{"metric": "reward_mean", "min": 0}]},
        {"id": "full-optimizer-unobserved", "mode": mode, "requires_conditions": ["verl_file_metrics"],
         "requires_capabilities": ["full_optimizer"], "min_exposure": {},
         "checks": [{"metric": "grad_norm", "max": 10}]}]
    spec = {"schema_version": 1, "format": "verl-file/v1", "manifest_sha256": canonical_hash(manifest),
            "origin": "synthetic", "mode": mode, "mapping_valid": True,
            "producer": {"framework": "verl", "revision": "0" * 40},
            "first_train_step": 1,
            "metrics": {"grad_norm": "actor/grad_norm", "reward_mean": "critic/rewards/mean"}}
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    manifest_path, spec_path, log = path / "manifest.json", path / "verl-spec.json", path / "metrics.jsonl"
    for target, value in ((manifest_path, manifest), (spec_path, spec)):
        target.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = [{"step": 0, "data": {"val/synthetic_score": 0.5}}]
    for step in range(1, 302 if scenario == "late_gradient" else 5):
        grad = 100 if scenario == "late_gradient" and step == 301 else 1
        if scenario == "null_gradient" and step == 4:
            grad = None
        rows.append({"step": step, "data": {"training/global_step": step, "actor/grad_norm": grad,
                                            "critic/rewards/mean": 0.5 + step * 0.001}})
    raw = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    if scenario == "damaged_suffix":
        raw += '{"step": 5, "data":'
    log.write_text(raw, encoding="utf-8")
    return {"manifest": manifest_path, "spec": spec_path, "log": log}


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scenario", choices=SCENARIOS, default="healthy")
    args = parser.parse_args(argv)
    try:
        paths = create_demo(args.out, args.scenario)
    except (ContractError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("synthetic fixture only; no verl, model or hardware execution")
    print(json.dumps({key: str(value) for key, value in paths.items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
