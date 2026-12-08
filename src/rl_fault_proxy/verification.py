"""Recheck an imported bundle against its pinned JSON source artifacts."""

from pathlib import Path

from .checks import assess
from .contracts import ContractError, canonical_hash, load_json, validate_manifest
from .native_probe import import_native_probe
from .planner import make_plan
from .report import render_markdown


def verify_import(bundle_dir: str | Path, source_dir: str | Path) -> dict:
    bundle = Path(bundle_dir)
    if bundle.is_symlink() or not bundle.is_dir():
        raise ContractError("import bundle must be a regular directory")

    names = ("manifest.json", "plan.json", "evidence.json", "report.json",
             "import-spec.json", "import-receipt.json")
    saved = {}
    for name in names:
        path = bundle / name
        if path.is_symlink() or not path.is_file():
            raise ContractError(f"missing or nonregular import bundle file: {name}")
        saved[name] = load_json(path)
    markdown_path = bundle / "report.md"
    if markdown_path.is_symlink() or not markdown_path.is_file():
        raise ContractError("missing or nonregular import bundle file: report.md")
    markdown = markdown_path.read_text(encoding="utf-8")

    manifest = saved["manifest.json"]
    validate_manifest(manifest)
    if manifest["backend"] != "import":
        raise ContractError("verify-import requires backend=import")
    evidence, receipt = import_native_probe(manifest, Path(source_dir), saved["import-spec.json"])
    expected = {"plan.json": make_plan(manifest), "evidence.json": evidence,
                "report.json": assess(manifest, evidence), "import-receipt.json": receipt}
    for name, value in expected.items():
        if canonical_hash(saved[name]) != canonical_hash(value):
            raise ContractError(f"import bundle mismatch: {name}")
    if markdown != render_markdown(expected["report.json"]):
        raise ContractError("import bundle mismatch: report.md")
    return {"status": "verified", "scope": "import integrity and deterministic reassessment only",
            "artifact_count": len(receipt["artifacts"]),
            "manifest_sha256": canonical_hash(manifest)}


def verify_events(bundle_dir: str | Path, trace: str | Path) -> dict:
    """Reassess a saved event bundle from its exact source trace without writing files."""
    from .online_events import import_event_trace

    bundle = Path(bundle_dir)
    if bundle.is_symlink() or not bundle.is_dir():
        raise ContractError("event bundle must be a regular directory")
    names = ("manifest.json", "plan.json", "evidence.json", "report.json", "events-receipt.json")
    saved = {}
    for name in names:
        path = bundle / name
        if path.is_symlink() or not path.is_file():
            raise ContractError(f"missing or nonregular event bundle file: {name}")
        saved[name] = load_json(path)
    markdown_path = bundle / "report.md"
    if markdown_path.is_symlink() or not markdown_path.is_file():
        raise ContractError("missing or nonregular event bundle file: report.md")
    markdown = markdown_path.read_text(encoding="utf-8")
    manifest = saved["manifest.json"]
    validate_manifest(manifest)
    if manifest["backend"] != "import":
        raise ContractError("verify-events requires backend=import")
    evidence, receipt = import_event_trace(manifest, Path(trace))
    expected = {"plan.json": make_plan(manifest), "evidence.json": evidence,
                "report.json": assess(manifest, evidence), "events-receipt.json": receipt}
    for name, value in expected.items():
        if canonical_hash(saved[name]) != canonical_hash(value):
            raise ContractError(f"event bundle mismatch: {name}")
    if markdown != render_markdown(expected["report.json"]):
        raise ContractError("event bundle mismatch: report.md")
    return {"status": "verified", "scope": "event-artifact consistency and deterministic reassessment only",
            "origin": evidence["origin"], "artifact_count": len(receipt["artifacts"]),
            "manifest_sha256": canonical_hash(manifest)}


def verify_verl(bundle_dir: str | Path, log: str | Path) -> dict:
    """Recompute a file-logger bundle; this does not authenticate a training run."""
    from .verl_metrics import import_verl_metrics

    bundle = Path(bundle_dir)
    if bundle.is_symlink() or not bundle.is_dir():
        raise ContractError("verl bundle must be a regular directory")
    saved = {}
    for name in ("manifest.json", "plan.json", "evidence.json", "report.json", "verl-spec.json", "verl-receipt.json"):
        path = bundle / name
        if path.is_symlink() or not path.is_file():
            raise ContractError(f"missing or nonregular verl bundle file: {name}")
        saved[name] = load_json(path)
    markdown_path = bundle / "report.md"
    if markdown_path.is_symlink() or not markdown_path.is_file():
        raise ContractError("missing or nonregular verl bundle file: report.md")
    manifest = saved["manifest.json"]
    evidence, receipt = import_verl_metrics(manifest, Path(log), saved["verl-spec.json"])
    report = assess(manifest, evidence)
    report["limitations"].extend(receipt["limitations"])
    expected = {"plan.json": make_plan(manifest), "evidence.json": evidence,
                "report.json": report, "verl-receipt.json": receipt}
    for name, value in expected.items():
        if canonical_hash(saved[name]) != canonical_hash(value):
            raise ContractError(f"verl bundle mismatch: {name}")
    if markdown_path.read_text(encoding="utf-8") != render_markdown(report):
        raise ContractError("verl bundle mismatch: report.md")
    return {"status": "verified", "scope": "verl file-artifact consistency and deterministic reassessment only",
            "origin": evidence["origin"], "artifact_count": len(receipt["artifacts"]),
            "manifest_sha256": canonical_hash(manifest)}
