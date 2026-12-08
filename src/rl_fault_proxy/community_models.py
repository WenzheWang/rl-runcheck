"""Read-only, pinned Hugging Face checkpoint shortlist for fault-check planning.

Offline snapshots contain <root>/<owner>/<name>/model_info.json (the JSON from
GET /api/models/<owner>/<name>) and config.json (the JSON from that model's
resolve/<model_info.sha>/config.json). No model code or weights are loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


SCHEMA_VERSION = 1
SHA = re.compile(r"[0-9a-f]{40}\Z")
REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
BASE = "https://huggingface.co"
HUBS = (BASE, "https://hf-mirror.com")
MAX_SEARCH = 50
MAX_BYTES = 2_000_000
FULL_WEIGHT = re.compile(r"(model(?:\.safetensors)?|pytorch_model)(?:-(\d{5})-of-(\d{5}))?\.safetensors\Z")
INDEX_NAME = "model.safetensors.index.json"
MAX_INDEX_BYTES = 32 * 1024 * 1024
RECIPE_GUIDE = "https://github.com/verl-project/verl/blob/main/docs/ascend_tutorial/en/model_support/examples/qwen3_5_megatron_npu.md"
RECIPE_INDEX = {
    "Qwen/Qwen3.5-35B-A3B": ("examples/grpo_trainer/run_qwen3_5_35b_megatron.sh", 16),
    "Qwen/Qwen3.5-122B-A10B": ("examples/ascend_extras/grpo_trainer/run_qwen3_5_122b_a10b_32k_megatron.sh", 64),
    "Qwen/Qwen3.5-397B-A17B": ("examples/grpo_trainer/run_qwen3_5_397b_megatron.sh", 256),
}


class LookupFailure(ValueError):
    """A public metadata or snapshot identity could not be established."""


def _repo_id(value: str) -> str:
    if not REPO.fullmatch(value) or ".." in value.split("/"):
        raise LookupFailure(f"invalid owner/model ID: {value!r}")
    return value


def _json_url(url: str):
    limit = MAX_INDEX_BYTES if url.endswith("/" + INDEX_NAME) else MAX_BYTES
    request = Request(url, headers={"User-Agent": "rl-fault-proxy/0.1 metadata-only", "Accept": "application/json"})
    try:
        with urlopen(request, timeout=15) as response:
            data = response.read(limit + 1)
    except (HTTPError, URLError, TimeoutError) as exc:
        raise LookupFailure(f"metadata request failed ({url}): {exc}") from exc
    if len(data) > limit:
        raise LookupFailure(f"metadata response too large: {url}")
    try:
        return json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LookupFailure(f"invalid JSON at {url}: {exc}") from exc


def _json_file(path: Path):
    try:
        if path.stat().st_size > (MAX_INDEX_BYTES if path.name == INDEX_NAME else MAX_BYTES):
            raise LookupFailure(f"snapshot JSON too large: {path}")
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise LookupFailure(f"cannot read snapshot JSON {path}: {exc}") from exc


def _nested_config(config: dict) -> dict:
    text = config.get("text_config")
    return text if isinstance(text, dict) else config


def _positive_int(value):
    return value if type(value) is int and value > 0 else None


def _attention_types(config: dict) -> list[str]:
    raw = config.get("layer_types", config.get("attention_types", config.get("attention_type")))
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or not raw or any(not isinstance(x, str) or not x.strip() for x in raw):
        return []
    return sorted(set(raw))


def _layer_summary(config: dict) -> dict:
    layers = config.get("layer_types")
    count = _positive_int(config.get("num_hidden_layers"))
    if not isinstance(layers, list) or not layers or any(not isinstance(x, str) or not x for x in layers):
        return {"coverage": "unknown", "listed_layers": None, "expected_layers": count,
                "sequence_sha256": None, "type_counts": {}}
    counts = {kind: layers.count(kind) for kind in sorted(set(layers))}
    digest = hashlib.sha256(json.dumps(layers, separators=(",", ":")).encode()).hexdigest()
    return {"coverage": "complete" if count == len(layers) else "partial_or_pattern",
            "listed_layers": len(layers), "expected_layers": count,
            "sequence_sha256": digest, "type_counts": counts}


def _recipe_leads(repo_id: str) -> list[dict]:
    match = RECIPE_INDEX.get(repo_id)
    if match is None:
        return []
    script, npu_count = match
    return [{"stage": "GRPO", "framework": "verl + Megatron + vLLM",
             "device": "Ascend NPU", "default_npu_count": npu_count,
             "source_url": RECIPE_GUIDE, "script_path": script,
             "script_url": f"https://github.com/verl-project/verl/blob/main/{script}",
             "status": "official guide lead; current environment, precision, and execution unverified"}]


def _model_record(repo_id: str, info: dict, config: dict, source: str,
                  metadata_url: str | None = None, config_url: str | None = None,
                  shard_index: dict | None = None) -> dict:
    if not isinstance(info, dict) or not isinstance(config, dict):
        raise LookupFailure(f"{repo_id}: model_info and config must be JSON objects")
    if info.get("id") != repo_id:
        raise LookupFailure(f"{repo_id}: model_info.id does not match requested ID")
    sha = info.get("sha")
    if not isinstance(sha, str) or not SHA.fullmatch(sha):
        raise LookupFailure(f"{repo_id}: model_info.sha is not a fixed 40-hex revision")
    siblings = info.get("siblings")
    if not isinstance(siblings, list):
        raise LookupFailure(f"{repo_id}: model_info.siblings is missing")
    names = [x.get("rfilename") for x in siblings if isinstance(x, dict)]
    weights = sorted(x for x in names if isinstance(x, str) and FULL_WEIGHT.fullmatch(x))
    if "config.json" not in names:
        raise LookupFailure(f"{repo_id}: config.json is absent from pinned repository listing")
    if "adapter_config.json" in names:
        raise LookupFailure(f"{repo_id}: adapter_config.json present; full-model weights not established")
    if not weights:
        raise LookupFailure(f"{repo_id}: no root-level full-model safetensors weight file in pinned repository listing")
    parts = [FULL_WEIGHT.fullmatch(name).groups() for name in weights]
    file_check = "file_listing_only"
    if any(part[1] is not None for part in parts):
        if len({(prefix, count) for prefix, _, count in parts}) != 1:
            raise LookupFailure(f"{repo_id}: mixed shard families; cannot identify one weight set")
        total_parts = int(parts[0][2])
        if "model.safetensors.index.json" not in names:
            raise LookupFailure(f"{repo_id}: missing shard index")
        numbers = [int(part[1]) for part in parts]
        if numbers[0] == 0 or shard_index is not None or config.get("model_type") == "gpt_oss":
            mapping = shard_index.get("weight_map") if isinstance(shard_index, dict) else None
            if (not isinstance(mapping, dict) or not mapping
                    or any(not isinstance(k, str) or not k or not isinstance(v, str) for k, v in mapping.items())
                    or set(mapping.values()) != set(weights)):
                raise LookupFailure(f"{repo_id}: pinned tensor index does not match the listed model shards")
            file_check = "tensor_index_matches_listing"
        start = numbers[0]
        if (start not in (0, 1) or numbers != list(range(start, numbers[-1] + 1))
                or total_parts not in {numbers[-1], len(numbers)}):
            raise LookupFailure(f"{repo_id}: incomplete weight shard listing")
    cfg = _nested_config(config)
    root_type = config.get("model_type")
    root_type = root_type if isinstance(root_type, str) and root_type.strip() else None
    architectures = config.get("architectures")
    architectures = sorted(set(x for x in architectures if isinstance(x, str) and x)) if isinstance(architectures, list) else []
    model_type = cfg.get("model_type")
    model_type = model_type if isinstance(model_type, str) and model_type.strip() else None
    safe = info.get("safetensors")
    total = _positive_int(safe.get("total")) if isinstance(safe, dict) else None
    parameters = safe.get("parameters", {}) if isinstance(safe, dict) else {}
    storage_types = sorted(parameters) if isinstance(parameters, dict) else []
    num_experts = _positive_int(cfg.get("num_experts"))
    if num_experts is None and cfg.get("model_type") == "gpt_oss":
        num_experts = _positive_int(cfg.get("num_local_experts"))
    top_k = _positive_int(cfg.get("num_experts_per_tok"))
    quant = cfg.get("quantization_config", config.get("quantization_config"))
    quant_method = quant.get("quant_method") if isinstance(quant, dict) else None
    quant_method = quant_method if isinstance(quant_method, str) and quant_method else None
    declared_dtype = cfg.get("torch_dtype", cfg.get("dtype", config.get("torch_dtype", config.get("dtype"))))
    declared_dtype = declared_dtype if isinstance(declared_dtype, str) and declared_dtype else None
    return {
        "id": repo_id, "owner": repo_id.split("/", 1)[0], "revision": sha,
        "source_url": f"{BASE}/{repo_id}/tree/{sha}",
        "metadata_url": metadata_url or f"{BASE}/api/models/{repo_id}",
        "config_url": config_url or f"{BASE}/{repo_id}/resolve/{sha}/config.json",
        "metadata_source": source,
        "weights": {"format": "safetensors", "files": weights, "file_set_evidence": file_check, "parameter_count": total,
                    "storage_dtypes": storage_types,
                    "quantization_method_declared": quant_method, "source_dtype_declared": declared_dtype,
                    "execution_precision_verified": False},
        "recipe_leads": _recipe_leads(repo_id),
        "architecture": {
            "root_model_type": root_type, "root_architectures": architectures,
            "model_type": model_type, "attention_types": _attention_types(cfg),
            "layer_type_summary": _layer_summary(cfg),
            "num_hidden_layers": _positive_int(cfg.get("num_hidden_layers")),
            "hidden_size": _positive_int(cfg.get("hidden_size")),
            "intermediate_size": _positive_int(cfg.get("intermediate_size")),
            "num_experts": num_experts, "num_experts_per_tok": top_k,
        },
    }


def load_model(repo_id: str, snapshot_dir: Path | None = None, hub: str = BASE) -> dict:
    """Resolve only public metadata and the config at the exact repository SHA."""
    _repo_id(repo_id)
    if hub not in HUBS:
        raise LookupFailure("--hub must be https://huggingface.co or https://hf-mirror.com")
    if snapshot_dir is None:
        metadata_url = f"{hub}/api/models/{quote(repo_id, safe='/')}"
        info = _json_url(metadata_url)
        if not isinstance(info, dict) or not isinstance(info.get("sha"), str) or not SHA.fullmatch(info["sha"]):
            raise LookupFailure(f"{repo_id}: API returned no fixed 40-hex revision")
        sha = info["sha"]
        config_url = f"{hub}/{quote(repo_id, safe='/')}/resolve/{sha}/config.json"
        config = _json_url(config_url)
        source = "huggingface_api"
    else:
        folder = snapshot_dir.joinpath(*repo_id.split("/"))
        metadata_url = str(folder / "model_info.json")
        config_url = str(folder / "config.json")
        info = _json_file(Path(metadata_url))
        config = _json_file(Path(config_url))
        source = "offline_snapshot"
    # Standard numbered snapshots can be read offline using the original two-file
    # contract. For zero-based shards the suffix is ambiguous across producers.
    names = info.get("siblings", []) if isinstance(info, dict) else []
    filenames = [row.get("rfilename") for row in names if isinstance(row, dict)] if isinstance(names, list) else []
    indexed = INDEX_NAME in filenames
    shard_index = None
    if indexed and snapshot_dir is None:
        shard_index = _json_url(config_url.rsplit("/", 1)[0] + "/" + INDEX_NAME)
        if not isinstance(shard_index, dict):
            raise LookupFailure(f"{repo_id}: invalid tensor index")
    elif indexed and (folder / INDEX_NAME).is_file():
        shard_index = _json_file(folder / INDEX_NAME)
        if not isinstance(shard_index, dict):
            raise LookupFailure(f"{repo_id}: invalid tensor index")
    return _model_record(repo_id, info, config, source, metadata_url, config_url, shard_index)


def search_ids(owner: str, family: str, snapshot_dir: Path | None = None, hub: str = BASE) -> list[str]:
    """Return a bounded owner/family shortlist, never an exhaustive census."""
    if not family or "/" in family or len(family) > 100:
        raise LookupFailure("--search needs a nonempty family name without /")
    if snapshot_dir is not None:
        root = snapshot_dir / owner
        ids = [f"{owner}/{path.name}" for path in root.iterdir() if path.is_dir()] if root.is_dir() else []
    else:
        query = urlencode({"author": owner, "search": family, "limit": MAX_SEARCH})
        found = _json_url(f"{hub}/api/models?{query}")
        if not isinstance(found, list):
            raise LookupFailure("model search returned a non-list response")
        ids = [entry.get("id") for entry in found if isinstance(entry, dict)]
    return sorted({item for item in ids if isinstance(item, str) and REPO.fullmatch(item)
                   and item.split("/", 1)[0] == owner and family.casefold() in item.split("/", 1)[1].casefold()})[:MAX_SEARCH]


def _size_evidence(target: dict, candidate: dict) -> tuple[bool, str]:
    tp, cp = target["weights"]["parameter_count"], candidate["weights"]["parameter_count"]
    plain_counts = all(
        not model["weights"]["quantization_method_declared"] and
        model["weights"]["storage_dtypes"] and
        set(model["weights"]["storage_dtypes"]) <= {"BF16", "F16", "F32", "F64"}
        for model in (target, candidate)
    )
    if tp is not None and cp is not None and plain_counts:
        return cp < tp, f"safetensors parameter_count: candidate={cp}, target={tp}"
    ta, ca = target["architecture"], candidate["architecture"]
    fields = ("num_hidden_layers", "hidden_size", "intermediate_size")
    if all(ta[key] is not None and ca[key] is not None for key in fields):
        smaller = all(ca[key] <= ta[key] for key in fields) and any(ca[key] < ta[key] for key in fields)
        if ta["num_experts"] is not None or ca["num_experts"] is not None:
            smaller = smaller and ta["num_experts"] is not None and ca["num_experts"] is not None and ca["num_experts"] <= ta["num_experts"]
        evidence = ", ".join(f"{key}: candidate={ca[key]}, target={ta[key]}" for key in fields)
        return smaller, f"config dimension indicator only ({evidence}); raw storage counts not used"
    return False, "size unresolved: both parameter totals or comparable layer/width/intermediate dimensions are required"


def assess_candidate(target: dict, candidate: dict) -> dict:
    ta, ca = target["architecture"], candidate["architecture"]
    smaller, size_evidence = _size_evidence(target, candidate)
    same_owner = target["owner"] == candidate["owner"]
    same_type = ta["model_type"] is not None and ta["model_type"] == ca["model_type"]
    same_root = (ta["root_model_type"] is not None and ta["root_model_type"] == ca["root_model_type"]
                 and bool(set(ta["root_architectures"]) & set(ca["root_architectures"])))
    shared_attention = sorted(set(ta["attention_types"]) & set(ca["attention_types"]))
    common = same_owner and same_root and same_type and bool(shared_attention) and smaller
    moe = any("moe" in str(arch["model_type"]).casefold() for arch in (ta, ca)) or any(
        x is not None for x in (ta["num_experts"], ta["num_experts_per_tok"],
                              ca["num_experts"], ca["num_experts_per_tok"]))
    complete_moe = all(x is not None for x in (ta["num_experts"], ta["num_experts_per_tok"], ca["num_experts"], ca["num_experts_per_tok"]))
    same_moe = complete_moe and same_root and same_type and all(
        ta[key] == ca[key] for key in ("num_experts", "num_experts_per_tok"))
    routing = ("target_condition_replay" if moe and not same_moe else
               "expert_count_topk_match_only" if moe else
               "not_moe_in_config" if all(arch["model_type"] and arch["root_model_type"] for arch in (ta, ca)) else
               "unknown_architecture")
    gaps = []
    if not same_owner: gaps.append("different owner; official same-owner shortlist not established")
    if not same_root: gaps.append("root task/head model_type or architecture missing or different; shared full-model path not established")
    if not same_type: gaps.append("model_type missing or different")
    if not shared_attention: gaps.append("no known shared attention/layer type")
    if not smaller: gaps.append(size_evidence)
    if moe and not complete_moe: gaps.append("MoE expert count or top-k missing; router equivalence unknown")
    if moe and complete_moe and not same_moe: gaps.append("MoE expert count or top-k differs; replay target router conditions")
    gaps.extend(("execution precision and quantization behavior unverified; safetensors is a weight file format",
                 "hardware/backend, reward, training phase, and production topology unverified"))
    return {
        "candidate": candidate, "status": "shared_path_candidate" if common else "insufficient_for_shared_path",
        "common_path": {"eligible_for_precheck": common, "shared_attention_types": shared_attention,
                        "size_evidence": size_evidence, "explanation": "Configuration-only local text-block precheck; layer order and full RL task behavior are not established."},
        "router": {"expert_count_topk_match": same_moe if moe and complete_moe else None,
                   "route": routing},
        "checks": [
            {"check": "shared_model_path", "route": "candidate_precheck" if common else "unresolved",
             "basis": "same owner, root head and text model types, known shared layer type, and smaller size indicator; local precheck only"},
            {"check": "moe_routing", "route": routing,
             "basis": "explicit num_experts and num_experts_per_tok, config level only"},
            {"check": "execution_precision", "route": "unverified", "basis": "weight format does not establish execution dtype or quantization"},
            {"check": "reward_and_production_topology", "route": "unverified", "basis": "model metadata contains no run evidence"},
        ],
        "missing_or_unverified": gaps,
    }


def resolve(target_id: str, candidate_ids: list[str], family: str | None = None,
            snapshot_dir: Path | None = None, hub: str = BASE) -> dict:
    target = load_model(target_id, snapshot_dir, hub)
    owner = target["owner"]
    found = search_ids(owner, family, snapshot_dir, hub) if family else []
    ids = list(dict.fromkeys([*candidate_ids, *found]))
    ids = [item for item in ids if item != target_id]
    results = []
    for item in ids:
        try:
            candidate = load_model(item, snapshot_dir, hub)
            results.append(assess_candidate(target, candidate))
        except LookupFailure as exc:
            results.append({"candidate_id": item, "status": "error", "revision": None,
                            "source_url": f"{BASE}/{item}", "error": str(exc)})
    return {"schema_version": SCHEMA_VERSION, "target": target,
            "retrieval": {"mode": "offline_snapshot" if snapshot_dir is not None else "hub",
                          "hub": None if snapshot_dir is not None else hub,
                          "snapshot_dir": str(snapshot_dir) if snapshot_dir is not None else None},
            "search": {"owner": owner, "family": family, "limit": MAX_SEARCH if family else None,
                       "exhaustive": False, "returned_ids": found},
            "candidates": results,
            "limitations": ["Public metadata and pinned config only; no weights downloaded or model code run.",
                            "Search is owner and family bounded, not a census of all community checkpoints.",
                            "Offline snapshot JSON is user supplied; its config-to-SHA provenance is asserted by the snapshot producer, not cryptographically verified here."]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, metavar="ORG/MODEL")
    parser.add_argument("--candidate", action="append", default=[], metavar="ORG/MODEL")
    parser.add_argument("--search", metavar="FAMILY")
    parser.add_argument("--snapshot-dir", type=Path, metavar="PATH")
    parser.add_argument("--hub", choices=HUBS, default=BASE)
    args = parser.parse_args(argv)
    if not args.candidate and not args.search:
        parser.error("supply --candidate or --search")
    try:
        _repo_id(args.target)
        for item in args.candidate: _repo_id(item)
        report = resolve(args.target, args.candidate, args.search, args.snapshot_dir, args.hub)
    except LookupFailure as exc:
        print(json.dumps({"schema_version": SCHEMA_VERSION, "status": "error",
                          "target_id": args.target, "source_url": f"{BASE}/{args.target}",
                          "revision": None, "error": str(exc)}))
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 2 if any(item["status"] == "error" for item in report["candidates"]) else 0


if __name__ == "__main__":
    sys.exit(main())
