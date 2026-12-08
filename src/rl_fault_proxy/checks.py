"""Conservative assessment of declared evidence."""

from .contracts import ContractError, canonical_hash, validate_evidence, validate_manifest


def assess(manifest: dict, evidence: dict) -> dict:
    validate_manifest(manifest)
    validate_evidence(evidence)
    digest = canonical_hash(manifest)
    if evidence["run_id"] != manifest["run_id"] or evidence["manifest_sha256"] != digest:
        raise ContractError("evidence run_id or manifest_sha256 does not match manifest")
    known = {case["id"] for case in manifest["cases"]}
    extra = evidence["cases"].keys() - known
    if extra:
        raise ContractError(f"unexpected evidence case IDs: {sorted(extra)}")
    results = []
    for case in manifest["cases"]:
        record = evidence["cases"].get(case["id"])
        reasons = []
        observed_exposure = record["exposure"] if record else {}
        if record is None:
            verdict, reasons = "unknown", ["case evidence missing"]
        elif record["skipped"] or not record["mapping_valid"]:
            verdict = "unknown"
            reasons = ["case skipped" if record["skipped"] else "proxy mapping invalid"]
        else:
            capabilities = set(record["capabilities"])
            if manifest["proxy"]["update_scope"] == "adapter_only":
                capabilities -= {"backbone_update", "full_optimizer"}
            missing_conditions = set(case["requires_conditions"]) - set(record["activated_conditions"])
            missing_capabilities = set(case["requires_capabilities"]) - capabilities
            if record["mode"] != case["mode"] or missing_conditions or missing_capabilities:
                verdict = "uncovered"
                if record["mode"] != case["mode"]:
                    reasons.append("mode mismatch")
                if missing_conditions:
                    reasons.append(f"conditions absent: {', '.join(sorted(missing_conditions))}")
                if missing_capabilities:
                    reasons.append(f"capabilities absent: {', '.join(sorted(missing_capabilities))}")
            else:
                violations, missing_metrics = [], []
                for check in case["checks"]:
                    metric = check["metric"]
                    values = record["metrics"].get(metric, [])
                    if not values or any(value is None for value in values):
                        missing_metrics.append(metric)
                    for value in values:
                        if value is not None and (("min" in check and value < check["min"]) or
                                                  ("max" in check and value > check["max"])):
                            violations.append(metric)
                if violations:
                    verdict = "anomaly"
                    reasons.append(f"bound violated: {', '.join(sorted(set(violations)))}")
                elif missing_metrics:
                    verdict = "unknown"
                    reasons.append(f"metric observations missing or null: {', '.join(sorted(missing_metrics))}")
                else:
                    short = [key for key, minimum in case["min_exposure"].items()
                             if key not in observed_exposure or observed_exposure[key] < minimum]
                    if short:
                        verdict = "uncovered"
                        reasons.append(f"minimum exposure unmet: {', '.join(sorted(short))}")
                    else:
                        verdict = "pass"
                        reasons.append("all declared checks within bounds at required exposure")
        results.append({"id": case["id"], "mode": case["mode"], "verdict": verdict,
                        "reasons": reasons, "exposure": observed_exposure})
    counts = {name: sum(c["verdict"] == name for c in results)
              for name in ("pass", "anomaly", "unknown", "uncovered")}
    overall = next((name for name in ("anomaly", "unknown", "uncovered") if counts[name]), "pass")
    return {"schema_version": 1, "run_id": manifest["run_id"], "manifest_sha256": digest,
            "evidence_sha256": canonical_hash(evidence),
            "checker_id": "rl-fault-proxy/0.1.0",
            "declared_checker_version": manifest["evaluation"]["checker_version"],
            "origin": evidence["origin"], "overall": overall, "counts": counts, "cases": results,
            "limitations": ["Synthetic smoke evidence is not real hardware or RL validation."
                            if evidence["origin"] == "synthetic" else
                            "Imported evidence declarations are not authenticated coverage.",
                            "Reward ascent alone does not establish fault coverage.",
                            "A pass applies only to configured checks and declarations, not original full-model stability."]}
