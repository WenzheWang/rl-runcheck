"""Declarative candidate planning; no transform is executed here."""

from .contracts import canonical_hash, validate_manifest


def make_plan(manifest: dict) -> dict:
    validate_manifest(manifest)
    plan = {
        "schema_version": 1,
        "run_id": manifest["run_id"],
        "manifest_sha256": canonical_hash(manifest),
        "backend": manifest["backend"],
        "candidate_transforms": manifest["proxy"]["transforms"],
        "cases": [{"id": c["id"], "mode": c["mode"],
                   "requires_conditions": c["requires_conditions"],
                   "requires_capabilities": c["requires_capabilities"],
                   "min_exposure": c["min_exposure"]} for c in manifest["cases"]],
        "limitations": ["Candidate transforms are declarations only; no pruning or training is executed."],
    }
    if "event_contract" in manifest:
        plan["event_contract"] = manifest["event_contract"]
    return plan
