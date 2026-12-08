"""Import archived Inferact canary and single-position scorer evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .contracts import ContractError, parse_json


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _location(value: Any) -> tuple[Any, Any]:
    return (value.get("trajectory"), value.get("response_index")) if isinstance(value, dict) else (None, None)


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_F32_BITS = re.compile(r"[0-9a-f]{8}\Z")


def _valid_location(value: Any) -> bool:
    trajectory, position = _location(value)
    return isinstance(trajectory, str) and bool(trajectory) and type(position) is int and position >= 0


def _native_bits(value: Any) -> str | None:
    if not isinstance(value, list) or len(value) < 3 or value[-2] != "f32":
        return None
    bits = value[-1]
    return bits if isinstance(bits, str) and _F32_BITS.fullmatch(bits) else None


def import_parity(canary: dict, scorer: dict, *, source_hashes: dict | None = None) -> dict:
    """Check archived receipts and first-position association, without rerunning audit.py."""
    if not isinstance(canary, dict) or not isinstance(scorer, dict):
        raise ContractError("canary and scorer must be JSON objects")
    body = canary.get("canary")
    if not isinstance(body, dict) or not isinstance(body.get("epochs"), list):
        raise ContractError("canary.epochs missing")
    identity = body.get("identity") if isinstance(body.get("identity"), dict) else {}
    rounds = canary.get("epochs")
    receipt_map = {item.get("step"): item for item in rounds if isinstance(item, dict)} if isinstance(rounds, list) else {}
    receipt_steps_complete = (isinstance(rounds, list) and len(rounds) == 3 and
                              all(isinstance(item, dict) for item in rounds) and
                              all(type(item.get("step")) is int for item in rounds) and
                              [item.get("step") for item in rounds] == [0, 1, 2])
    rows = []
    for epoch in body["epochs"]:
        if not isinstance(epoch, dict):
            raise ContractError("invalid canary epoch")
        step = epoch.get("step")
        comparison = epoch.get("comparison") if isinstance(epoch.get("comparison"), dict) else {}
        receipt = receipt_map.get(step, {})
        weight = epoch.get("weight_sha256")
        tensors, changed = epoch.get("tensors"), epoch.get("changed_tensors")
        receipt_status = "verified_in_archive" if (type(step) is int and isinstance(receipt, dict) and
            receipt.get("weight_sha256") == weight and receipt.get("tensors") == epoch.get("tensors") and
            receipt.get("changed_tensors") == epoch.get("changed_tensors") and
            type(tensors) is int and tensors > 0 and type(changed) is int and 0 <= changed <= tensors and
            isinstance(weight, str) and _SHA256.fullmatch(weight)) else "unknown"
        rows.append({"step": step, "weight_sha256": weight, "weight_receipt": receipt_status,
                     "comparison_status": comparison.get("status"),
                     "native_mismatch_count": comparison.get("native_mismatch_count"),
                     "native_comparable_tokens": comparison.get("native_comparable_tokens"),
                     "over_limit_fraction": comparison.get("over_limit_fraction"),
                     "first_native_mismatch": comparison.get("first_native_mismatch"),
                     "first_over_limit": comparison.get("first_over_limit")})
    first = body["epochs"][0].get("comparison", {}) if body["epochs"] else {}
    native = first.get("first_native_mismatch") if isinstance(first, dict) else None
    trajectories = first.get("trajectories", []) if isinstance(first, dict) else []
    detail = next((entry.get("first_native_mismatch") for entry in trajectories
                   if isinstance(entry, dict) and _valid_location(native) and
                   _location(entry.get("first_native_mismatch")) == _location(native)), None) if isinstance(trajectories, list) else None
    actor_bits = _native_bits(scorer.get("actor_fp32_native"))
    rollout_bits = _native_bits(scorer.get("rollout_native"))
    native_candidate_bits = native.get("candidate_bits") if isinstance(native, dict) else None
    native_reference_bits = native.get("reference_bits") if isinstance(native, dict) else None
    checks = {
        "three_weight_receipts": receipt_steps_complete and len(rows) == 3 and [r["step"] for r in rows] == [0, 1, 2] and all(r["weight_receipt"] == "verified_in_archive" for r in rows),
        "all_rounds_measured": len(rows) == 3 and all(r["comparison_status"] == "MEASURED" for r in rows),
        "fixture_rows_match": isinstance(body.get("fixture_rows_sha256"), str) and bool(_SHA256.fullmatch(body["fixture_rows_sha256"])) and scorer.get("fixture_rows_sha256") == body["fixture_rows_sha256"],
        "snapshot_weight_match": bool(rows) and isinstance(rows[0]["weight_sha256"], str) and bool(_SHA256.fullmatch(rows[0]["weight_sha256"])) and scorer.get("weight_sha256") == rows[0]["weight_sha256"],
        "first_location_match": _valid_location(native) and isinstance(detail, dict) and _location(detail) == _location(native) and type(scorer.get("response_index")) is int and scorer.get("response_index") == _location(native)[1] and isinstance(scorer.get("trajectory"), str) and scorer.get("trajectory") == _location(native)[0],
        "target_token_match": isinstance(detail, dict) and type(detail.get("token_id")) is int and detail["token_id"] >= 0 and type(scorer.get("token_id")) is int and detail["token_id"] == scorer.get("token_id") and detail["token_id"] == native.get("token_id", detail["token_id"]),
        "native_bits_match": isinstance(detail, dict) and actor_bits is not None and rollout_bits is not None and isinstance(native_candidate_bits, str) and isinstance(native_reference_bits, str) and bool(_F32_BITS.fullmatch(native_candidate_bits)) and bool(_F32_BITS.fullmatch(native_reference_bits)) and actor_bits == native_candidate_bits and rollout_bits == native_reference_bits and detail.get("candidate_bits") == actor_bits and detail.get("reference_bits") == rollout_bits,
        "native_reproduced": scorer.get("actor_fp32_reproduced") is True and scorer.get("rollout_reproduced") is True,
        "model_directly_bound_in_scorer": isinstance(scorer.get("model_id"), str) and scorer.get("model_id") == identity.get("model_id"),
    }
    if not isinstance(identity.get("model_id"), str) or not identity.get("model_id"):
        checks["model_directly_bound_in_scorer"] = False
    linked_position = all(checks[key] for key in ("three_weight_receipts", "all_rounds_measured", "fixture_rows_match",
                                                  "snapshot_weight_match", "first_location_match", "target_token_match",
                                                  "native_bits_match", "native_reproduced"))
    return {"schema_version": 1, "status": "linked" if linked_position and checks["model_directly_bound_in_scorer"] else "unknown",
            "position_link": "matched" if linked_position else "unknown", "model_link": "direct" if checks["model_directly_bound_in_scorer"] else "unknown",
            "tool": {"name": "Inferact audit.py archived method", **(source_hashes or {})},
            "identity": {"model_id": identity.get("model_id"), "model_type": identity.get("model_type"),
                         "fixture_sha256": identity.get("fixture_sha256"), "scoring_sha256": identity.get("scoring_sha256")},
            "policy": body.get("policy"), "checks": checks, "rounds": rows,
            "scorer_position": {"trajectory": _location(native)[0], "response_index": scorer.get("response_index"),
                                "token_id": scorer.get("token_id"), "actor_bits": actor_bits,
                                "rollout_bits": rollout_bits,
                                "scope": scorer.get("scope")},
            "scope": "caller-supplied first-position scorer and canary evidence; no whole-network or device validation"}


def import_files(canary_path: Path, scorer_path: Path, *, audit_source: Path | None = None) -> dict:
    canary_bytes, scorer_bytes = canary_path.read_bytes(), scorer_path.read_bytes()
    canary = parse_json(canary_bytes, str(canary_path))
    scorer = parse_json(scorer_bytes, str(scorer_path))
    hashes = {"canary_path": str(canary_path), "canary_sha256": hashlib.sha256(canary_bytes).hexdigest(),
              "scorer_path": str(scorer_path), "scorer_sha256": hashlib.sha256(scorer_bytes).hexdigest()}
    manifest = canary_path.parent / "INPUTS.sha256"
    archived_audit_hash = None
    if manifest.is_file():
        manifest_bytes = manifest.read_bytes()
        hashes["archive_manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
        audit_hashes = []
        for line in manifest_bytes.decode("utf-8").splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and Path(parts[1].lstrip("* ")).name == "audit.py" and _SHA256.fullmatch(parts[0]):
                audit_hashes.append(parts[0])
        if len(audit_hashes) == 1:
            archived_audit_hash = audit_hashes[0]
    hashes["archived_audit_sha256"] = archived_audit_hash
    if audit_source is not None:
        current_hash = _digest(audit_source)
        hashes.update({"current_audit_path": str(audit_source), "current_audit_sha256": current_hash,
                       "current_matches_archive": current_hash == archived_audit_hash if archived_audit_hash else None})
    else:
        hashes["current_matches_archive"] = None
    return import_parity(canary, scorer, source_hashes=hashes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("canary", type=Path)
    parser.add_argument("scorer", type=Path)
    parser.add_argument("--audit-source", type=Path, help="explicit local audit.py for provenance comparison")
    args = parser.parse_args()
    print(json.dumps(import_files(args.canary, args.scorer, audit_source=args.audit_source), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
