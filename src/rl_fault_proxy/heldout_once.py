"""One-shot, evaluator-owned heldout settlement.

The task directory and inputs belong to an external trusted evaluator.
This is a local one-shot accounting boundary, not access control against another
process running as the same OS user, a second task directory, or a true blind
evaluation service. Candidate authors must receive only the public result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from .contracts import ContractError, canonical_hash, load_json, object_keys, parse_json
from .probe_search import _matrix, evaluate as evaluate_probes, fit
from .target_gate import check_target, validate_scope


_INPUTS = ("workload", "development", "fit", "heldout")


class EvaluationConsumedError(ContractError):
    """The one permitted settlement was consumed, including on failure."""


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sync_dir(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _private_json(directory: Path, name: str, value: dict) -> None:
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
    descriptor, temporary = tempfile.mkstemp(prefix=".settlement-", dir=directory)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, directory / name)
        _sync_dir(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_registered(directory: Path) -> dict:
    registration = parse_json((directory / "registration.json").read_bytes(), "registration")
    object_keys(registration, {"schema_version", "inputs"}, {"target_scope"}, "registration")
    if type(registration["schema_version"]) is not int or registration["schema_version"] != 1:
        raise ContractError("invalid evaluator registration")
    if not isinstance(registration["inputs"], dict) or set(registration["inputs"]) != set(_INPUTS):
        raise ContractError("invalid evaluator input registration")
    return registration


def _pin(path: str | Path) -> tuple[dict, bytes]:
    resolved = Path(path).resolve(strict=True)
    raw = resolved.read_bytes()
    return {"path": str(resolved), "sha256": _sha(raw)}, raw


def _registered_bytes(item: dict, name: str) -> bytes:
    content = Path(item["path"]).read_bytes()
    if _sha(content) != item["sha256"]:
        raise ContractError(f"registered {name} bytes changed")
    return content


def initialize(directory: str | Path, *, workload: str | Path, development: str | Path,
               frozen_fit: str | Path, heldout: str | Path, target_scope: str | Path | None = None) -> dict:
    """Freeze exact input bytes in a newly created private task directory."""
    paths = {"workload": workload, "development": development,
             "fit": frozen_fit, "heldout": heldout}
    pinned = {}
    raw = {}
    for key, path in paths.items():
        pinned[key], raw[key] = _pin(path)
    development_value = _matrix(parse_json(raw["development"], "development"), "development")
    heldout_value = _matrix(parse_json(raw["heldout"], "heldout"), "heldout")
    frozen_value = parse_json(raw["fit"], "fit")
    if development_value["task_id"] != heldout_value["task_id"]:
        raise ContractError("development and heldout task IDs differ")
    if canonical_hash(frozen_value) != canonical_hash(
            fit(development_value, max_plans=frozen_value["max_plans"])):
        raise ContractError("frozen fit does not match development input")
    registration = {"schema_version": 1, "inputs": pinned}
    if target_scope is not None:
        registration["target_scope"], scope_bytes = _pin(target_scope)
        scope = validate_scope(parse_json(scope_bytes, "target scope"))
        if scope["task_id"] != development_value["task_id"]:
            raise ContractError("target scope task_id differs from development")
    task = Path(directory)
    task.mkdir(mode=0o700, parents=False, exist_ok=False)
    os.chmod(task, 0o700)
    _private_json(task, "registration.json", registration)
    return {"initialized": True, "consumed": False}


def status(directory: str | Path) -> dict:
    """Report whether the single settlement has been consumed, without details."""
    task = Path(directory)
    if not task.is_dir():
        raise ContractError("evaluator task directory is missing")
    consumed = (task / "consumed").exists()
    initialized = (task / "registration.json").is_file()
    result = {"initialized": initialized, "consumed": consumed}
    if consumed:
        public = task / "public_result.json"
        if public.is_file():
            try:
                value = parse_json(public.read_bytes(), "public result")
                if set(value) == {"status", "next_step"} and \
                        value["status"] in {"passed_heldout", "failed_heldout", "not_evaluable"} and \
                        isinstance(value["next_step"], str):
                    result.update(value)
            except (ContractError, OSError):
                pass
        if "status" not in result:
            result.update(status="incomplete", next_step="private_evaluator_review")
    return result


def evaluate(directory: str | Path) -> dict:
    """Consume the task exactly once, including when input or evaluation fails."""
    task = Path(directory)
    try:
        descriptor = os.open(task / "consumed", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise EvaluationConsumedError("heldout settlement already consumed") from exc
    try:
        os.close(descriptor)
        _sync_dir(task)
        registration = _read_registered(task)
        values = {}
        for key in _INPUTS:
            content = _registered_bytes(registration["inputs"][key], key)
            if key != "workload":
                values[key] = parse_json(content, key)
        detailed = evaluate_probes(values["development"], values["fit"], values["heldout"])
        public = {"status": detailed["status"], "next_step": detailed["next_step"]}
        _private_json(task, "private_detail.json", detailed)
        _private_json(task, "public_result.json", public)
        return {"initialized": True, "consumed": True, **public}
    except Exception as exc:
        try:
            _private_json(task, "private_failure.json",
                          {"error_type": type(exc).__name__, "detail": str(exc)})
        except Exception:
            pass
        raise EvaluationConsumedError(
            "heldout settlement failed and was consumed; evaluator must inspect private records") from None


def evaluate_target(directory, *, suite, baseline, candidate, workload, accounting, attempt_map) -> dict:
    """Settle the registered target once, under the evaluator's filesystem authority."""
    task = Path(directory)
    if status(task).get("status") != "passed_heldout":
        raise ContractError("target assessment requires a passed heldout settlement")
    try:
        descriptor = os.open(task / "target-consumed", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise EvaluationConsumedError("target settlement already consumed") from exc
    try:
        os.close(descriptor)
        _sync_dir(task)
        registration = _read_registered(task)
        if "target_scope" not in registration:
            raise ContractError("target scope must be frozen at initialization")
        scope_bytes = _registered_bytes(registration["target_scope"], "target scope")
        scope = parse_json(scope_bytes, "target scope")
        fit_bytes = _registered_bytes(registration["inputs"]["fit"], "fit")
        fit_digest = canonical_hash(parse_json(fit_bytes, "fit"))
        detail = load_json(task / "private_detail.json")
        if detail.get("status") != "passed_heldout" or detail.get("frozen_fit_sha256") != fit_digest:
            raise ContractError("heldout settlement does not match the registered fit")
        verdict = check_target(scope, fit_digest, load_json(suite), load_json(baseline),
                               load_json(candidate), workload=workload, accounting=accounting,
                               attempt_map=load_json(attempt_map))
        public = {"status": verdict["status"], "diagnostic_fit_sha256": fit_digest,
                  "candidate_strategy_sha256": verdict["candidate_strategy_sha256"],
                  "target_scope_sha256": _sha(scope_bytes)}
        _private_json(task, "private_target_detail.json", verdict)
        _private_json(task, "public_target_result.json", public)
        return public
    except Exception as exc:
        try:
            _private_json(task, "private_target_failure.json",
                          {"error_type": type(exc).__name__, "detail": str(exc)})
        except OSError:
            pass
        raise EvaluationConsumedError(
            "target settlement failed and was consumed; evaluator must inspect private records") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("init", help="evaluator only: freeze one private task directory")
    create.add_argument("task_dir", type=Path)
    for name in _INPUTS:
        create.add_argument("--" + name, required=True, type=Path)
    create.add_argument("--target-scope", type=Path)
    for command in ("evaluate", "status"):
        commands.add_parser(command).add_argument("task_dir", type=Path)
    target = commands.add_parser("evaluate-target", help="evaluator only: settle the frozen target comparison")
    target.add_argument("task_dir", type=Path)
    for name in ("suite", "baseline", "candidate", "workload", "accounting", "attempt-map"):
        target.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            result = initialize(args.task_dir, workload=args.workload,
                                development=args.development, frozen_fit=args.fit,
                                heldout=args.heldout, target_scope=args.target_scope)
        elif args.command == "evaluate":
            result = evaluate(args.task_dir)
        elif args.command == "evaluate-target":
            result = evaluate_target(args.task_dir, suite=args.suite, baseline=args.baseline,
                                     candidate=args.candidate, workload=args.workload,
                                     accounting=args.accounting, attempt_map=args.attempt_map)
        else:
            result = status(args.task_dir)
        print(json.dumps(result, sort_keys=True))
        return 0
    except (ContractError, OSError, ValueError, TypeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
