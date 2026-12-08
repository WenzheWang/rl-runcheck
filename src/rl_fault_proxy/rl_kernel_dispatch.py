"""Verify reported RL-Kernel operator calls in a pinned worker readback inventory."""

from hashlib import sha256
from pathlib import Path
import re

from .contracts import ContractError, parse_json


ENDPOINTS = {"megatron": "training", "vllm": "rollout"}
MODULES = {"attention", "ffn", "logp"}


def audit(spec: dict, directory: Path) -> dict:
    """Check exact files and require positive call evidence for declared modules."""
    if (type(spec.get("schema_version")) is not int or spec["schema_version"] != 1
            or set(spec) != {"schema_version", "source_commit", "run_id", "workers"}
            or not _hex(spec["source_commit"], 40)
            or not isinstance(spec["run_id"], str) or not spec["run_id"].strip()):
        raise ContractError("invalid RL-Kernel readback manifest")
    workers = spec["workers"]
    if not isinstance(workers, dict) or not workers:
        raise ContractError("readback manifest must declare workers")
    if any(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.json", name) is None
           for name in workers):
        raise ContractError("readback manifest names must be JSON basenames")
    if {path.name for path in directory.glob("*.json")} != set(workers):
        raise ContractError("readback JSON inventory differs from the manifest")
    results = {}
    failed = False
    missing_run_identity = []
    unknown = False
    endpoint_coverage = set()
    for name, expected in sorted(workers.items()):
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ContractError(f"{name}: expected a regular readback file")
        if not isinstance(expected, dict) or set(expected) != {"sha256", "framework", "operators"}:
            raise ContractError(f"{name}: invalid worker specification")
        framework = expected["framework"]
        modules = expected["operators"]
        if not isinstance(framework, str) or framework not in ENDPOINTS:
            raise ContractError(f"{name}: invalid framework")
        if (not isinstance(modules, dict) or not modules or not set(modules) <= MODULES
                or any(case != "R/R" for case in modules.values())):
            raise ContractError(f"{name}: only explicit R/R operator claims are supported")
        raw = path.read_bytes()
        if not _hex(expected["sha256"], 64) or sha256(raw).hexdigest() != expected["sha256"]:
            raise ContractError(f"{name}: readback SHA-256 mismatch")
        record = parse_json(raw, name)
        if (record.get("framework") != framework or record.get("target") != ENDPOINTS[framework]
                or record.get("run_id", spec["run_id"]) != spec["run_id"]):
            raise ContractError(f"{name}: readback identity mismatch")
        if "run_id" not in record:
            missing_run_identity.append(name)
        fallbacks = record.get("fallbacks")
        if fallbacks is not None and not isinstance(fallbacks, list):
            raise ContractError(f"{name}: invalid fallback list")
        observed = record.get("operators")
        hooks = record.get("installed_hooks")
        if not isinstance(observed, dict) or not isinstance(hooks, dict):
            raise ContractError(f"{name}: readback requires operator and installed hook objects")
        worker_result = {"framework": framework, "target": ENDPOINTS[framework],
                         "reported_fallback_events": None if fallbacks is None else len(fallbacks),
                         "operators": {}}
        failed |= bool(fallbacks)
        unknown |= fallbacks is None
        for module, case in sorted(modules.items()):
            result = _operator(observed.get(module), module in hooks, case)
            worker_result["operators"][module] = result
            failed |= result["status"] == "rejected"
            unknown |= result["status"] == "unverified"
        results[name] = worker_result
        endpoint_coverage.add(framework)
    reported_status = "rejected" if failed else "unverified" if unknown else "verified"
    status = "unverified" if reported_status == "verified" and missing_run_identity else reported_status
    return {"schema_version": 1, "run_id": spec["run_id"], "source_commit": spec["source_commit"],
            "status": status, "reported_dispatch_status": reported_status,
            "missing_worker_run_ids": missing_run_identity,
            "scope": "manifest-listed worker reports only",
            "declares_training_and_rollout": endpoint_coverage == ENDPOINTS.keys(),
            "workers": results}


def _hex(value, length: int) -> bool:
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def _operator(record, installed: bool, case: str) -> dict:
    if record is None:
        return {"status": "unverified", "reason": "no operator readback"}
    if not isinstance(record, dict) or not isinstance(record.get("provenance"), dict):
        raise ContractError("invalid operator readback")
    calls = record.get("call_count")
    if type(calls) is not int or calls < 0:
        raise ContractError("invalid operator call count")
    implementation = record.get("implementation")
    backend = record.get("backend_id")
    fallback = record["provenance"].get("fallback")
    if fallback is not None and type(fallback) is not bool:
        raise ContractError("invalid operator fallback flag")
    if fallback is True or (calls > 0 and
            (implementation != "rl_kernel" or not isinstance(backend, str)
             or not backend.startswith("rlkernel.") or record.get("case_id") != case)):
        status = "rejected"
    elif not installed or calls == 0 or fallback is None:
        status = "unverified"
    else:
        status = "verified"
    return {"status": status, "hook_installed": installed, "call_count": calls,
            "implementation": implementation, "backend_id": backend, "fallback_reported": fallback}
