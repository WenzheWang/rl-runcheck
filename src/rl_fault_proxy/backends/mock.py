"""Deterministic synthetic evidence generator. No model code is run."""

import math

from ..contracts import ContractError, canonical_hash, validate_manifest


class MockBackend:
    def __init__(self, scenario: str = "healthy") -> None:
        if scenario not in ("healthy", "late_failure"):
            raise ContractError("unsupported mock scenario")
        self.scenario = scenario

    def execute(self, manifest: dict) -> dict:
        validate_manifest(manifest)
        if manifest["backend"] != "mock":
            raise ContractError("MockBackend requires backend=mock")
        late = next((c for c in manifest["cases"] if c["mode"] == "L"), None)
        if self.scenario == "late_failure" and late is None:
            raise ContractError("late_failure requires an L case")
        cases = {}
        for case in manifest["cases"]:
            metrics = {}
            for check in case["checks"]:
                if "min" in check and "max" in check:
                    value = check["min"] / 2 + check["max"] / 2
                    # Subnormal midpoint rounding must not move a healthy sample
                    # outside a closed interval (including min == max).
                    value = max(check["min"], min(check["max"], value))
                elif "min" in check:
                    value = check["min"]
                else:
                    value = check["max"]
                metrics[check["metric"]] = [value]
            if self.scenario == "late_failure" and case is late:
                check = case["checks"][0]
                try:
                    boundary = float(check["max"] if "max" in check else check["min"])
                except OverflowError as exc:
                    raise ContractError("mock cannot create finite out-of-bound observation") from exc
                direction = math.inf if "max" in check else -math.inf
                violating = math.nextafter(boundary, direction)
                if not math.isfinite(violating) or not (
                    violating > check["max"] if "max" in check else violating < check["min"]
                ):
                    raise ContractError("mock cannot create finite out-of-bound observation")
                metrics[check["metric"]] = [violating]
            cases[case["id"]] = {"mode": case["mode"],
                "activated_conditions": case["requires_conditions"],
                "capabilities": case["requires_capabilities"], "exposure": case["min_exposure"],
                "metrics": metrics, "mapping_valid": True, "skipped": False}
        return {"schema_version": 1, "run_id": manifest["run_id"],
                "manifest_sha256": canonical_hash(manifest), "origin": "synthetic",
                "producer": f"MockBackend/{self.scenario}", "cases": cases}
