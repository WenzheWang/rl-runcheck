"""Read pinned native probe JSON without importing the producer or loading .pt.

This adapter rechecks response observations. It is not an online RL executor.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path
import re

from .contracts import (ContractError, canonical_hash, nonempty, number,
                        object_keys, parse_json, validate_evidence, validate_manifest)

ADAPTER = "glm53-native-json/v1"
PATTERN = re.compile(r"(?:contract|summary|process|driver-completed|rollout-\d+|"
                     r"pairs-\d+-rank-\d+|forward-\d+-rank-\d+-mb-\d+|"
                     r"weights-\d+-rank-\d+|error-[\w-]+)\.json\Z")
SHA = re.compile(r"[a-f0-9]{64}\Z")


def bindings_hash(manifest: dict) -> str:
    return canonical_hash({key: manifest[key] for key in ("model", "proxy", "evaluation")})


def _integer(value, where, minimum=0):
    if type(value) is not int or value < minimum:
        raise ContractError(f"{where}: expected integer >= {minimum}")
    return value


def _read_snapshot(root: Path) -> tuple[dict[str, bytes], list[dict]]:
    if root.is_symlink() or not root.is_dir():
        raise ContractError("probe source must be a regular directory, not a symlink")
    paths = sorted((p for p in root.iterdir() if PATTERN.fullmatch(p.name)), key=lambda p: p.name)
    if len(paths) > 1024:
        raise ContractError("probe JSON input exceeds 1024 files")
    blobs, artifacts, stamps = {}, [], {}
    total = 0
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ContractError(f"not a regular probe artifact: {path.name}")
        stat = path.stat()
        stamps[path.name] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if stat.st_size > 32 * 1024 * 1024:
            raise ContractError(f"probe JSON exceeds 32 MiB: {path.name}")
        data = path.read_bytes()
        total += len(data)
        if len(data) > 32 * 1024 * 1024 or total > 128 * 1024 * 1024:
            raise ContractError("probe JSON input exceeds memory budget")
        blobs[path.name] = data
        artifacts.append({"path": path.name, "sha256": hashlib.sha256(data).hexdigest(),
                          "size_bytes": len(data)})
    current_names = sorted(p.name for p in root.iterdir() if PATTERN.fullmatch(p.name))
    if current_names != sorted(blobs):
        raise ContractError("probe source changed during snapshot")
    for path in paths:
        stat = path.stat()
        if path.is_symlink() or stamps[path.name] != (stat.st_ino, stat.st_size, stat.st_mtime_ns):
            raise ContractError("probe source changed during snapshot")
    return blobs, artifacts


def _identity(row):
    if not isinstance(row, dict):
        raise ContractError("sample must be an object")
    if not isinstance(row.get("token_hash"), str) or not SHA.fullmatch(row["token_hash"]):
        raise ContractError("invalid token hash")
    n = _integer(row.get("response_length"), "response_length", 1)
    mask = row.get("loss_mask")
    if not isinstance(mask, list) or len(mask) != n or not any(mask):
        raise ContractError("missing/empty/misaligned loss mask")
    if any(type(v) not in (int, float) or v not in (0, 1) for v in mask):
        raise ContractError("loss mask must be binary")
    return row["token_hash"], n, tuple(mask)


def _samples(obj):
    rows = obj.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ContractError("samples must be nonempty")
    for row in rows:
        _identity(row)
    return rows


def _deltas(rows, *, require_total=False):
    deltas = []
    for row in rows:
        _, n, mask = _identity(row)
        if require_total or "total_length" in row:
            _integer(row.get("total_length"), "total_length", n + 1)
        if require_total:
            ids = row.get("response_token_ids")
            if not isinstance(ids, list) or len(ids) != n or any(type(v) is not int or v < 0 for v in ids):
                raise ContractError("missing/malformed response token IDs")
        train, roll = row.get("train_log_probs"), row.get("rollout_log_probs")
        if not isinstance(train, list) or not isinstance(roll, list) or len(train) != n or len(roll) != n:
            raise ContractError("missing/empty/misaligned response logprobs")
        for value in train + roll:
            number(value, "logprob")
            if value > 1e-5:
                raise ContractError("positive logprob: invalid producer semantics")
        for a, b, keep in zip(train, roll, mask):
            delta = a - b
            number(delta, "logprob delta")
            if keep:
                deltas.append(abs(delta))
    return deltas


def _stats(rows, *, require_total=False):
    deltas = _deltas(rows, require_total=require_total)
    # Divide before summing to avoid overflowing an otherwise finite mean.
    return math.fsum(x / len(deltas) for x in deltas), max(deltas)


def import_native_probe(manifest: dict, source_dir: str | Path, spec: dict) -> tuple[dict, dict]:
    validate_manifest(manifest)
    if manifest["backend"] != "import":
        raise ContractError("native probe import requires backend=import")
    object_keys(spec, {"schema_version", "adapter", "origin", "producer_revision",
                       "contract_sha256", "bindings_sha256", "mapping_valid"}, set(), "import spec")
    if type(spec["schema_version"]) is not int or spec["schema_version"] != 1 or spec["adapter"] != ADAPTER:
        raise ContractError("unsupported native probe import protocol")
    if spec["origin"] not in ("synthetic", "imported"):
        raise ContractError("import origin must be explicitly synthetic or imported")
    nonempty(spec["producer_revision"], "producer_revision")
    if type(spec["mapping_valid"]) is not bool:
        raise ContractError("mapping_valid must be an explicit boolean declaration")
    for key in ("contract_sha256", "bindings_sha256"):
        if not isinstance(spec[key], str) or not SHA.fullmatch(spec[key]):
            raise ContractError(f"invalid {key}")
    if spec["bindings_sha256"] != bindings_hash(manifest):
        raise ContractError("import spec model/proxy/evaluation bindings mismatch")
    blobs, artifacts = _read_snapshot(Path(source_dir))
    if "contract.json" not in blobs or hashlib.sha256(blobs["contract.json"]).hexdigest() != spec["contract_sha256"]:
        raise ContractError("probe contract missing or hash mismatch")
    cfg = parse_json(blobs["contract.json"], "contract.json")
    if type(cfg.get("schema")) is not int or cfg["schema"] != 1 or cfg.get("rounds") != 2 or type(cfg.get("rounds")) is not int:
        raise ContractError("only native schema=1, exactly two rounds are supported")
    if cfg.get("mode") not in ("fixed", "update"):
        raise ContractError("only fixed/update native numerical probes are supported")
    batch = _integer(cfg.get("batch_size"), "batch_size", 1)
    issues = []

    def read(name):
        if name not in blobs:
            raise ContractError(f"missing {name}")
        return parse_json(blobs[name], name)

    metrics = {key: [] for key in ("recompute_mean_abs", "recompute_max_abs", "forward_mean_abs", "forward_max_abs")}
    conditions = ["native_json_artifacts", f"native_{cfg['mode']}_mode"]
    capabilities = []
    versions, fingerprints = [], []
    generated_tokens = 0
    complete_rollouts = True
    recompute_observed, forward_observed = False, False
    for rid in range(2):
        roll, pairs = None, None
        pair_shards = []
        try:
            roll = _samples(read(f"rollout-{rid}.json"))
            if len(roll) != batch:
                raise ContractError("rollout sample count mismatch")
            generated_tokens += sum(r["response_length"] for r in roll)
        except (ContractError, ValueError, TypeError) as exc:
            roll = None
            complete_rollouts = False
            issues.append(f"round {rid} rollout: {exc}")
        version = None
        if roll is not None:
            try:
                per_sample = []
                for row in roll:
                    values = row.get("weight_versions")
                    if not isinstance(values, list) or len(values) != 1:
                        raise ContractError("missing/mixed policy versions")
                    nonempty(values[0], "policy version")
                    per_sample.append(values[0])
                if len(set(per_sample)) != 1:
                    raise ContractError("mixed policy versions across rollout samples")
                version = per_sample[0]
            except ContractError as exc:
                issues.append(f"round {rid} policy versions: {exc}")
        versions.append(version)
        try:
            names = sorted(n for n in blobs if re.fullmatch(rf"pairs-{rid}-rank-\d+\.json", n))
            if not names:
                raise ContractError("no comparison shards")
            pair_shards = [read(n) for n in names]
            size = _integer(pair_shards[0].get("dp_size"), "dp_size", 1)
            dp, ranks = [], []
            for name, shard in zip(names, pair_shards):
                rank = _integer(shard.get("rank"), "rank")
                dp_rank = _integer(shard.get("dp_rank"), "dp_rank")
                if name != f"pairs-{rid}-rank-{rank}.json" or _integer(shard.get("dp_size"), "dp_size", 1) != size:
                    raise ContractError("shard filename/rank or DP size mismatch")
                if "rollout_id" in shard and (type(shard["rollout_id"]) is not int or shard["rollout_id"] != rid):
                    raise ContractError("shard rollout ID mismatch")
                dp.append(dp_rank)
                ranks.append(rank)
            if len(names) != size or sorted(dp) != list(range(size)) or len(set(ranks)) != len(ranks):
                raise ContractError("missing/duplicate DP comparison shards")
            pairs = [r for shard in pair_shards for r in _samples(shard)]
            if roll is None or Counter(map(_identity, pairs)) != Counter(map(_identity, roll)):
                raise ContractError("rollout/training token, mask or response mismatch")
            mean, maximum = _stats(pairs, require_total=True)
            metrics["recompute_mean_abs"].append(mean)
            metrics["recompute_max_abs"].append(maximum)
            recompute_observed = True
        except (ContractError, ValueError, TypeError, OverflowError) as exc:
            pairs = None
            metrics["recompute_mean_abs"].append(None)
            metrics["recompute_max_abs"].append(None)
            issues.append(f"round {rid} recompute: {exc}")
        try:
            if pairs is None:
                raise ContractError("valid paired observations unavailable")
            expected_ranks = {s["rank"] for s in pair_shards}
            names = sorted(n for n in blobs if re.fullmatch(rf"forward-{rid}-rank-\d+-mb-\d+\.json", n))
            observed = {int(re.fullmatch(rf"forward-{rid}-rank-(\d+)-mb-\d+\.json", n).group(1)) for n in names}
            if observed != expected_ranks:
                raise ContractError("missing/unexpected gradient-enabled forward ranks")
            # The paired reference itself must match, not only the token/mask hashes.
            def reference(row):
                _deltas([row])
                return _identity(row), tuple(row["rollout_log_probs"])
            forward = []
            for shard in pair_shards:
                rank = shard["rank"]
                rank_names = [n for n in names if re.fullmatch(rf"forward-{rid}-rank-{rank}-mb-\d+\.json", n)]
                microbatches = sorted(int(re.fullmatch(rf"forward-{rid}-rank-{rank}-mb-(\d+)\.json", n).group(1))
                                      for n in rank_names)
                if microbatches != list(range(len(rank_names))):
                    raise ContractError("missing/duplicate forward microbatch IDs")
                rank_forward = [r for name in rank_names for r in _samples(read(name))]
                if Counter(map(reference, rank_forward)) != Counter(map(reference, _samples(shard))):
                    raise ContractError(f"forward token/mask/reference mismatch for rank {rank}")
                forward.extend(rank_forward)
            mean, maximum = _stats(forward)
            metrics["forward_mean_abs"].append(mean)
            metrics["forward_max_abs"].append(maximum)
            forward_observed = True
        except (ContractError, ValueError, TypeError, OverflowError) as exc:
            metrics["forward_mean_abs"].append(None)
            metrics["forward_max_abs"].append(None)
            issues.append(f"round {rid} forward: {exc}")
        try:
            names = sorted(n for n in blobs if re.fullmatch(rf"weights-{rid}-rank-\d+\.json", n))
            if not names:
                raise ContractError("missing sampled parameter fingerprints")
            weights = [read(n) for n in names]
            world = _integer(weights[0].get("world_size"), "world_size", 1)
            by_rank = {}
            for name, weight in zip(names, weights):
                rank = _integer(weight.get("rank"), "weight rank")
                digest = weight.get("sample_digest")
                if _integer(weight.get("world_size"), "world_size", 1) != world or name != f"weights-{rid}-rank-{rank}.json" or rank in by_rank:
                    raise ContractError("weight world size/rank mismatch")
                _integer(weight.get("tensor_count"), "tensor_count", 1)
                if "rollout_id" in weight and (type(weight["rollout_id"]) is not int or weight["rollout_id"] != rid):
                    raise ContractError("weight rollout ID mismatch")
                if not isinstance(digest, str) or not SHA.fullmatch(digest):
                    raise ContractError("invalid sampled parameter digest")
                by_rank[rank] = digest
            if len(by_rank) != world or sorted(by_rank) != list(range(world)):
                raise ContractError("missing parameter fingerprint rank")
            observed_pair_ranks = {s["rank"] for s in pair_shards if type(s.get("rank")) is int}
            if not observed_pair_ranks.issubset(by_rank):
                raise ContractError("parameter fingerprints omit observed pair ranks")
            fingerprints.append(by_rank)
        except (ContractError, ValueError, TypeError) as exc:
            fingerprints.append(None)
            issues.append(f"round {rid} weights: {exc}")
    # Capabilities mean a valid observation exists, not that all rounds exist.
    # Missing rounds remain null, so they cannot pass; observed faults survive.
    if recompute_observed:
        capabilities.append("response_logprob_recompute")
    if forward_observed:
        capabilities.append("response_logprob_forward")
    if forward_observed:
        conditions.append("observed_fixed_token_round")
    if all(value is not None for value in metrics["forward_max_abs"]):
        conditions.append("complete_two_round_forward")
    metrics["policy_version_refresh"] = [int(versions[0] != versions[1])] if all(v is not None for v in versions) else [None]
    if all(f is not None for f in fingerprints) and fingerprints[0].keys() == fingerprints[1].keys():
        metrics["sampled_weight_change"] = [int(fingerprints[0] != fingerprints[1])]
        capabilities.append("sampled_weight_observation")
    else:
        metrics["sampled_weight_change"] = [None]
    for name, metric, expected in (("process.json", "native_process_success", {"state": "exited", "returncode": 0}),
                                   ("driver-completed.json", "driver_completed", {"completed": True})):
        try:
            obj = read(name)
            # Bool/number equality is insufficient for completion evidence.
            metrics[metric] = [int(canonical_hash(obj) == canonical_hash(expected))]
        except ContractError as exc:
            metrics[metric] = [None]
            issues.append(f"{name}: {exc}")
    metrics["native_rank_errors"] = [sum(n.startswith("error-") for n in blobs)]
    exposure = {"generated_tokens": generated_tokens} if complete_rollouts else {}
    evidence = {"schema_version": 1, "run_id": manifest["run_id"], "manifest_sha256": canonical_hash(manifest),
                "origin": spec["origin"], "producer": f"{ADAPTER}; producer_revision={spec['producer_revision']}",
                "cases": {case["id"]: {"mode": "F", "activated_conditions": conditions.copy(),
                          "capabilities": capabilities.copy(), "exposure": exposure.copy(),
                          "metrics": {key: values.copy() for key, values in metrics.items()},
                          "mapping_valid": spec["mapping_valid"], "skipped": False}
                          for case in manifest["cases"]}}
    validate_evidence(evidence)
    receipt = {"schema_version": 1, "adapter": ADAPTER, "spec_sha256": canonical_hash(spec),
               "manifest_sha256": canonical_hash(manifest), "evidence_sha256": canonical_hash(evidence),
               "artifacts": artifacts, "issues": issues,
               "limitations": ["JSON observation checks only; no .pt, gradients or optimizer states loaded.",
                               "Producer revision, model/data bindings and mapping validity are declarations, not authentication.",
                               "Rank completeness is relative to producer-reported sizes, not independent cluster membership.",
                               "Token hashes are producer declarations; full prompt token IDs are not available.",
                               "This NLL probe does not establish S/R/L online RL coverage or full-backbone updates.",
                               "No optimizer update count is inferred from two rollout rounds."]}
    return evidence, receipt
