"""Import bounded verl FileLogger scalar records as declared, prefix-only evidence."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import re
import stat

from .contracts import (ContractError, canonical_hash, nonempty, object_keys,
                        parse_json, validate_evidence, validate_manifest)

MAX_BYTES = 64 * 1024 * 1024
MAX_LINES = 100_000
MAX_LINE_BYTES = 1024 * 1024
SHA = re.compile(r"[0-9a-f]{64}\Z")
REVISION = re.compile(r"[0-9a-f]{40}\Z")
METRIC = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
RESERVED = {"source_prefix_valid", "logged_train_records", "logged_step_span"}


def validate_spec(manifest: dict, spec: dict) -> dict:
    validate_manifest(manifest)
    if manifest["backend"] != "import":
        raise ContractError("verl metric import requires backend=import")
    object_keys(spec, {"schema_version", "format", "manifest_sha256", "origin", "mode",
                       "mapping_valid", "producer", "first_train_step", "metrics"}, set(), "verl spec")
    if type(spec["schema_version"]) is not int or spec["schema_version"] != 1 or spec["format"] != "verl-file/v1":
        raise ContractError("unsupported verl file spec")
    digest = spec["manifest_sha256"]
    if not isinstance(digest, str) or not SHA.fullmatch(digest) or digest != canonical_hash(manifest):
        raise ContractError("verl spec manifest_sha256 mismatch")
    if spec["origin"] not in ("synthetic", "imported"):
        raise ContractError("invalid verl origin")
    if spec["mode"] not in ("S", "L"):
        raise ContractError("verl mode must be S or L")
    if type(spec["mapping_valid"]) is not bool:
        raise ContractError("mapping_valid must be boolean")
    object_keys(spec["producer"], {"framework", "revision"}, set(), "verl producer")
    if spec["producer"]["framework"] not in ("verl", "verl-ascend"):
        raise ContractError("unsupported verl producer framework")
    revision = spec["producer"]["revision"]
    if not isinstance(revision, str) or not REVISION.fullmatch(revision):
        raise ContractError("producer revision must be 40 lowercase hex digits")
    if type(spec["first_train_step"]) is not int or spec["first_train_step"] < 1:
        raise ContractError("first_train_step must be integer >= 1")
    mapping = spec["metrics"]
    if not isinstance(mapping, dict) or not 1 <= len(mapping) <= 64:
        raise ContractError("metrics must map 1..64 names")
    sources = []
    for name, source in mapping.items():
        if not isinstance(name, str) or not METRIC.fullmatch(name) or name in RESERVED:
            raise ContractError(f"invalid or reserved output metric: {name}")
        nonempty(source, f"metrics.{name}")
        sources.append(source)
    if len(set(sources)) != len(sources):
        raise ContractError("duplicate source metric keys")
    return spec


def _snapshot(path: Path) -> bytes:
    try:
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_BYTES:
            raise ContractError("verl log must be a regular nonsymlink file <= 64 MiB")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                raise ContractError("verl log changed during snapshot")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                blob = stream.read(MAX_BYTES + 1)
            after_fd = os.fstat(fd)
        finally:
            os.close(fd)
        after = path.lstat()
    except OSError as exc:
        raise ContractError(f"verl log: {exc}") from exc
    if len(blob) > MAX_BYTES:
        raise ContractError("verl log exceeds 64 MiB")
    if not blob:
        raise ContractError("verl log is empty")
    stamp = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if not stat.S_ISREG(after.st_mode) or stamp(before) != stamp(after_fd) or stamp(before) != stamp(after) or len(blob) != before.st_size:
        raise ContractError("verl log changed during snapshot")
    return blob


def import_verl_metrics(manifest: dict, log_path: str | Path, spec: dict) -> tuple[dict, dict]:
    validate_spec(manifest, spec)
    path = Path(log_path)
    blob = _snapshot(path)
    lines = blob.splitlines(keepends=True)
    if len(lines) > MAX_LINES:
        raise ContractError("verl log exceeds 100000 lines")
    if any(len(line) > MAX_LINE_BYTES for line in lines):
        raise ContractError("verl log line exceeds 1 MiB")
    metrics = {name: [] for name in spec["metrics"]}
    issues = []
    ignored = 0
    first = last = None
    for index, raw in enumerate(lines, 1):
        try:
            row = parse_json(raw, f"line {index}")
            object_keys(row, {"step", "data"}, set(), f"line {index}")
            if type(row["step"]) is not int or row["step"] < 0 or not isinstance(row["data"], dict):
                raise ContractError("step must be nonnegative integer and data must be an object")
            data = row["data"]
            if "training/global_step" not in data:
                ignored += 1
                continue
            step = data["training/global_step"]
            expected = spec["first_train_step"] if last is None else last + 1
            if type(step) is not int or step != row["step"] or step != expected:
                raise ContractError(f"training step mismatch, gap, or duplicate: expected {expected}")
            values = {}
            for name, source in spec["metrics"].items():
                value = data.get(source)
                if value is not None:
                    try:
                        valid = type(value) in (int, float) and math.isfinite(value)
                    except OverflowError:
                        valid = False
                    if not valid:
                        raise ContractError(f"invalid scalar for {source}")
                values[name] = value
        except (ContractError, ValueError, TypeError) as exc:
            issues.append(f"line {index}: {exc}")
            break
        first = step if first is None else first
        last = step
        for name, value in values.items():
            metrics[name].append(value)
    accepted = 0 if first is None else last - first + 1
    if issues:
        for values in metrics.values():
            values.append(None)
    metrics.update(source_prefix_valid=[None if issues else 1],
                   logged_train_records=[accepted], logged_step_span=[accepted])
    record = {"mode": spec["mode"], "activated_conditions": ["verl_file_metrics"],
              "capabilities": ["aggregate_scalar_metrics"], "exposure": {},
              "metrics": metrics, "mapping_valid": spec["mapping_valid"], "skipped": False}
    evidence = {"schema_version": 1, "run_id": manifest["run_id"],
                "manifest_sha256": canonical_hash(manifest), "origin": spec["origin"],
                "producer": f"{spec['producer']['framework']}@{spec['producer']['revision']}",
                "cases": {case["id"]: {**record, "activated_conditions": record["activated_conditions"].copy(),
                                       "capabilities": record["capabilities"].copy(),
                                       "exposure": {}, "metrics": {k: v.copy() for k, v in metrics.items()}}
                          for case in manifest["cases"]}}
    validate_evidence(evidence)
    receipt = {"schema_version": 1, "format": "verl-file/v1",
               "manifest_sha256": canonical_hash(manifest), "spec_sha256": canonical_hash(spec),
               "evidence_sha256": canonical_hash(evidence), "producer": spec["producer"].copy(),
               "artifacts": [{"path": path.name, "sha256": hashlib.sha256(blob).hexdigest(),
                              "size_bytes": len(blob)}],
               "accepted_train_records": accepted, "ignored_nontraining_records": ignored,
               "total_lines": len(lines), "first_observed_train_step": first,
               "last_observed_train_step": last, "issues": issues,
               "limitations": ["Source binding is a declaration, not authentication.",
                               "Logged global step does not establish optimizer exposure.",
                               "No completion, ACK, rank, reward correctness, or full-parameter proof.",
                               "orjson NaN/Inf may become null, indistinguishable from missing data.",
                               "Only the valid log prefix is accepted after suffix damage; a null sentinel marks each mapped scalar incomplete."]}
    return evidence, receipt
