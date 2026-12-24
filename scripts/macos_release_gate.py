#!/usr/bin/env python3
"""Bind a macOS 26 ARM64 offline replay to the canonical release wheel."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
BUILD_NAME = "wheel-build.json"
BUILD_SCHEMA = "rl-runcheck-wheel-build/v1"
RECEIPT_NAME = "macos-release-receipt.json"
RECEIPT_SCHEMA = "rl-runcheck-macos-release-receipt/v1"
SUMMARY_NAME = "validation-summary.json"
REQUIRED_EXITS = {
    "healthy_ci": 0, "fault_ci": 10, "repaired_ci": 0, "missing_ci": 20,
    "mm_reload_healthy": 0, "mm_reload_fault": 10, "mm_reload_missing": 20,
}
REPLAY_INPUTS = (
    "scripts/verify_release_wheel.py",
    "examples/bf16-rollout-reload/public-receipt.json",
    "examples/vllm-mm-reload/healthy/vllm-mm-reload.json",
    "examples/vllm-mm-reload/fault/vllm-mm-reload.json",
    "examples/vllm-mm-reload/missing/vllm-mm-reload.json",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    return value


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def git_head():
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def replay_inputs():
    return {path: digest(ROOT / path) for path in REPLAY_INPUTS}


def build_manifest(bundle, validation):
    summary = read_json(validation)
    wheels = list(bundle.glob("*.whl"))
    if len(wheels) != 1 or summary.get("status") != "passed":
        raise ValueError("expected one canonical wheel from a successful CPU build")
    wheel = wheels[0]
    identity = {"filename": wheel.name, "sha256": digest(wheel)}
    if summary.get("wheel") != identity:
        raise ValueError("the canonical wheel does not match the CPU build summary")
    manifest = {"schema": BUILD_SCHEMA, "commit": git_head(), "wheel": identity,
                "replay_inputs": replay_inputs()}
    write_json(bundle / BUILD_NAME, manifest)
    (bundle / "wheel.sha256").write_text(f"{identity['sha256']}  {wheel.name}\n", encoding="utf-8")


def load_build(bundle, commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("expected a full release commit SHA")
    build = read_json(bundle / BUILD_NAME)
    if build.get("schema") != BUILD_SCHEMA or build.get("commit") != commit:
        raise ValueError("canonical build commit does not match the release commit")
    wheels = list(bundle.glob("*.whl"))
    if len(wheels) != 1 or build.get("wheel") != {"filename": wheels[0].name, "sha256": digest(wheels[0])}:
        raise ValueError("canonical wheel filename or SHA-256 does not match the build manifest")
    if build.get("replay_inputs") != replay_inputs():
        raise ValueError("macOS replay inputs do not match the canonical build")
    return build, wheels[0]


def check_summary(summary, build):
    if summary.get("schema") != "rl-runcheck-release-wheel-validation/v1" or summary.get("status") != "passed":
        raise ValueError("macOS offline replay did not pass")
    env = summary.get("platform", {})
    if (env.get("system"), env.get("machine")) != ("Darwin", "arm64") or not re.match(
            r"^macOS-26\.", env.get("platform", "")):
        raise ValueError("the receipt requires native macOS 26 ARM64")
    python = summary.get("python", {})
    if python.get("implementation") != "CPython" or not re.match(r"^3\.12\.", python.get("version", "")):
        raise ValueError("the receipt requires CPython 3.12")
    if summary.get("install") != {"offline": True, "no_dependencies": True, "isolated_venv": True}:
        raise ValueError("the receipt requires an isolated offline installation")
    wheel = build["wheel"]
    if summary.get("wheel") != {**wheel, "expected_sha256": wheel["sha256"]}:
        raise ValueError("macOS replay verified a different wheel")
    seen = {}
    for case in summary.get("cases", []):
        name = case.get("name")
        observed = case.get("observed")
        if (not isinstance(name, str) or name in seen or not isinstance(observed, dict)
                or type(observed.get("exit")) is not int or case.get("expected") != observed):
            raise ValueError("macOS replay has duplicate, invalid, or failed cases")
        seen[name] = observed["exit"]
    if any(seen.get(case) != code for case, code in REQUIRED_EXITS.items()):
        raise ValueError("macOS replay is missing a required case or exit code")


def record(bundle, out):
    if (platform.system() != "Darwin" or platform.machine() != "arm64"
            or not platform.mac_ver()[0].startswith("26.")
            or platform.python_implementation() != "CPython" or sys.version_info[:2] != (3, 12)):
        raise ValueError("run the offline verification with CPython 3.12 on macOS 26 ARM64")
    build, wheel = load_build(bundle, git_head())
    if subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip():
        raise ValueError("use a clean checkout of the canonical build commit")
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/verify_release_wheel.py"),
                    "--wheel", str(wheel), "--sha256", build["wheel"]["sha256"], "--out", str(out)],
                   check=True)
    if build["replay_inputs"] != replay_inputs():
        raise ValueError("macOS replay inputs changed during validation")
    summary = out / SUMMARY_NAME
    check_summary(read_json(summary), build)
    write_json(out / RECEIPT_NAME, {"schema": RECEIPT_SCHEMA, "build": build,
                                  "summary_sha256": digest(summary)})


def check(bundle, evidence, commit):
    build, _ = load_build(bundle, commit)
    receipt = read_json(evidence / RECEIPT_NAME)
    if receipt.get("schema") != RECEIPT_SCHEMA or receipt.get("build") != build:
        raise ValueError("macOS receipt does not bind to the canonical commit and wheel")
    summary = evidence / SUMMARY_NAME
    if receipt.get("summary_sha256") != digest(summary):
        raise ValueError("macOS validation summary does not match its receipt")
    check_summary(read_json(summary), build)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build-manifest").add_argument("--validation", type=Path, required=True)
    commands.add_parser("record").add_argument("--out", type=Path, required=True)
    verify = commands.add_parser("check")
    verify.add_argument("--commit", required=True)
    verify.add_argument("--evidence", type=Path, required=True)
    for command in commands.choices.values():
        command.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "build-manifest":
            build_manifest(args.bundle, args.validation)
        elif args.command == "record":
            record(args.bundle, args.out)
        else:
            check(args.bundle, args.evidence, args.commit)
            print(f"macOS offline release gate passed for {args.commit}")
    except (OSError, ValueError, TypeError, AttributeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"macOS release gate: {exc}\n")


if __name__ == "__main__":
    main()
