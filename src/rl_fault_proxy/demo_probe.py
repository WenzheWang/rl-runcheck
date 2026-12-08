"""Generate explicit synthetic producer-shaped JSON for offline integration tests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .contracts import ContractError
from .native_probe import ADAPTER, bindings_hash


def create_demo(path: Path, scenario: str = "healthy") -> dict:
    if scenario not in ("healthy", "logprob_error"):
        raise ContractError("unsupported synthetic native fixture scenario")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    source = path / "probe-run"
    source.mkdir()

    def write(target, obj):
        target.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    manifest = {"schema_version": 1, "run_id": f"synthetic-native-{scenario}", "backend": "import",
                "model": {"id": "synthetic-native-model", "revision": "fixture-v1"},
                "proxy": {"id": "synthetic-candidate", "update_scope": "full_parameter", "transforms": [],
                          "mapping_id": "synthetic-mapping-v1"},
                "evaluation": {"dataset_id": "synthetic-response-tokens-v1", "split": "development",
                               "oracle_id": "synthetic-rollout-logprob", "checker_version": "v1"},
                "cases": [
                    {"id": "response-alignment", "mode": "F", "requires_conditions": ["native_json_artifacts"],
                     "requires_capabilities": [], "min_exposure": {},
                     "checks": [{"metric": key, "max": 1e-5} for key in
                                ("recompute_mean_abs", "recompute_max_abs", "forward_mean_abs", "forward_max_abs")]},
                    {"id": "sampled-update-observation", "mode": "F", "requires_conditions": ["native_update_mode"],
                     "requires_capabilities": [], "min_exposure": {},
                     "checks": [{"metric": "policy_version_refresh", "min": 1},
                                {"metric": "sampled_weight_change", "min": 1}]},
                    {"id": "native-completion", "mode": "F", "requires_conditions": ["native_json_artifacts"],
                     "requires_capabilities": [], "min_exposure": {},
                     "checks": [{"metric": "native_process_success", "min": 1},
                                {"metric": "driver_completed", "min": 1},
                                {"metric": "native_rank_errors", "max": 0}]},
                    {"id": "long-online-not-observed", "mode": "L", "requires_conditions": ["long_online_rollout"],
                     "requires_capabilities": ["full_optimizer"], "min_exposure": {"optimizer_updates": 400},
                     "checks": [{"metric": "policy_divergence", "max": 0.2}]}
                ]}
    write(source / "contract.json", {"schema": 1, "rounds": 2, "mode": "update", "batch_size": 1,
                                      "device": "synthetic", "mean_atol": 1e-5, "max_atol": 1e-5})
    write(source / "process.json", {"state": "exited", "returncode": 0})
    write(source / "driver-completed.json", {"completed": True})
    write(source / "summary.json", {"status": "PASS", "note": "synthetic; importer never trusts this verdict"})
    for rid in (0, 1):
        row = {"token_hash": hashlib.sha256(b"[1,2,3]").hexdigest(), "response_length": 2,
               "loss_mask": [1, 1], "total_length": 3, "train_log_probs": [-1.0, -2.0],
               "rollout_log_probs": [-1.0, -2.0], "response_token_ids": [2, 3]}
        rollout = {key: row[key] for key in ("token_hash", "response_length", "loss_mask")}
        rollout["weight_versions"] = [str(rid)]
        write(source / f"rollout-{rid}.json", {"samples": [rollout]})
        write(source / f"pairs-{rid}-rank-0.json", {"rollout_id": rid, "rank": 0,
                                                 "dp_size": 1, "dp_rank": 0, "samples": [row]})
        # The real loss hook emits no total_length in forward observations.
        row = {key: value for key, value in row.items() if key not in ("total_length", "response_token_ids")}
        if scenario == "logprob_error" and rid == 1:
            row = dict(row, train_log_probs=[-1.0, -3.0])
        write(source / f"forward-{rid}-rank-0-mb-0.json", {"samples": [row]})
        write(source / f"weights-{rid}-rank-0.json", {"rollout_id": rid, "rank": 0,
              "world_size": 1, "sample_digest": hashlib.sha256(f"fixture-{rid}".encode()).hexdigest(),
              "tensor_count": 1, "scope": "synthetic sampled values"})
    spec = {"schema_version": 1, "adapter": ADAPTER, "origin": "synthetic",
            "producer_revision": "synthetic-producer-fixture-v1",
            "contract_sha256": hashlib.sha256((source / "contract.json").read_bytes()).hexdigest(),
            "bindings_sha256": bindings_hash(manifest), "mapping_valid": True}
    manifest_path, spec_path = path / "manifest.json", path / "import-spec.json"
    write(manifest_path, manifest)
    write(spec_path, spec)
    return {"manifest": manifest_path, "spec": spec_path, "source_dir": source}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scenario", choices=("healthy", "logprob_error"), default="healthy")
    args = parser.parse_args()
    try:
        paths = create_demo(args.out, args.scenario)
    except (ContractError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print("synthetic fixture only; no training or hardware execution")
    print(json.dumps({key: str(path) for key, path in paths.items()}))


if __name__ == "__main__":
    main()
