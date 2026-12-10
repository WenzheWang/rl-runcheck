#!/usr/bin/env python3
"""Benchmark synthetic launcher capture selection without changing production code."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time

from rl_fault_proxy.diagnostic_evidence import capture_evidence


SIZES = (1, 10, 100)
JOB_ID = "42"


def _write_update(capture: Path, step: int) -> None:
    """Match LauncherEvidenceTests.write_update's complete canonical shape."""
    update = capture / f"update-{step:08d}"
    update.mkdir()
    identity = {"job_id": JOB_ID, "worker_id": "rollout-0", "update_id": f"update-{step}",
                "policy_version": str(step)}
    request_id = f"synthetic-request-for-step-{step}"
    digest = "a" * 64
    rows = {
        "plan": dict(identity, schema_version=1, step=step, parameter="model.norm.weight", requests=1),
        "actor": dict(identity, digest=digest),
        "wire": dict(identity, digest=digest, dtype="torch.bfloat16", shape=[16], nbytes=32),
        "transfer": dict(identity, digest=digest),
        "worker": dict(identity, digest=digest),
        "request-0": dict(identity, request_id=request_id, weight_sha256=digest),
        "trajectory-0": {"job_id": JOB_ID, "update_id": identity["update_id"], "request_id": request_id,
                         "prompt_ids": [1, 2], "response_ids": [3]},
    }
    for name, row in rows.items():
        (update / f"{name}.json").write_text(
            json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
        )


def _validate(report: dict, step: int, label: str) -> None:
    if report.get("check_status") != "worker_observed":
        raise RuntimeError(f"{label}: expected worker_observed, got {report.get('check_status')!r}")
    observed = report.get("observed_update")
    if not isinstance(observed, dict) or observed.get("step") != step:
        raise RuntimeError(f"{label}: expected selected step {step}, got {observed!r}")


def _in_process(capture: Path, step: int) -> dict:
    return capture_evidence(capture, JOB_ID, step)


def _subprocess(cli: Path, capture: Path, step: int) -> dict:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [str(cli), "diagnose", "capture", str(capture), "--job-id", JOB_ID, "--step", str(step)],
        cwd=capture.parent, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"CLI benchmark exited {result.returncode}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def _measure(captures: dict[int, Path], warmups: int, repeats: int, cli: Path | None) -> dict:
    samples = {size: [] for size in SIZES}
    total_rounds = warmups + repeats
    for round_index in range(total_rounds):
        order = SIZES[round_index % len(SIZES):] + SIZES[:round_index % len(SIZES)]
        for size in order:
            step = size - 1
            start = time.perf_counter_ns()
            report = _subprocess(cli, captures[size], step) if cli is not None else _in_process(captures[size], step)
            elapsed = time.perf_counter_ns() - start
            _validate(report, step, "CLI" if cli is not None else "in-process")
            if round_index >= warmups:
                samples[size].append(elapsed)
    return {
        str(size): {
            "updates": size,
            "selected_step": size - 1,
            "verdict": "worker_observed",
            "samples_ns": samples[size],
            "median_ns": int(statistics.median(samples[size])),
            "sample_range_ns": [min(samples[size]), max(samples[size])],
        }
        for size in SIZES
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new JSON file; omit to write JSON only to stdout")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--cli", type=Path,
                        help="optional installed rl-runcheck entrypoint for a separate subprocess wall benchmark")
    args = parser.parse_args()
    if args.warmups < 2:
        parser.error("--warmups must be at least 2")
    if args.repeats < 7:
        parser.error("--repeats must be at least 7")
    cli = args.cli.resolve() if args.cli is not None else None
    module = Path(capture_evidence.__code__.co_filename).resolve()
    if cli is not None:
        scripts = Path(sysconfig.get_path("scripts")).resolve()
        if cli.parent != scripts or cli.name not in ("rl-runcheck", "rl-runcheck.exe") or not cli.is_file():
            parser.error("--cli must name the rl-runcheck entrypoint in the invoking Python environment")
        if not module.is_relative_to(Path(sys.prefix).resolve()):
            parser.error("the diagnostic module must be installed in the same Python environment as --cli")
    if args.out is not None and args.out.exists():
        parser.error("--out must be a new path")

    with tempfile.TemporaryDirectory(prefix="rl-runcheck-benchmark-") as temporary:
        root = Path(temporary)
        captures = {}
        for size in SIZES:
            capture = root / f"capture-{size}"
            capture.mkdir()
            for step in range(size):
                _write_update(capture, step)
            captures[size] = capture
        result: dict[str, object] = {
            "schema": "rl-runcheck-capture-benchmark/v1",
            "origin": "synthetic",
            "warning": "Warm synthetic filesystem microbenchmark; not a training or production performance claim.",
            "operation": "capture_evidence with an explicitly selected final step",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "python": {"version": sys.version, "implementation": platform.python_implementation()},
            "platform": platform.platform(),
            "package_version": importlib.metadata.version("rl-fault-proxy"),
            "diagnostic_module_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "timer": "time.perf_counter_ns",
            "schedule": {"warmups": args.warmups, "repeats": args.repeats,
                         "interleaved": True, "rotated_order": list(SIZES)},
            "in_process_capture_evidence": _measure(captures, args.warmups, args.repeats, None),
        }
        if cli is not None:
            result["installed_cli_subprocess_wall"] = {
                "entrypoint": str(cli),
                "entrypoint_sha256": hashlib.sha256(cli.read_bytes()).hexdigest(),
                "includes": "process startup, CLI parse, capture inspection, JSON rendering",
                "measurements": _measure(captures, args.warmups, args.repeats, cli),
            }

    output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        sys.stdout.write(output)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
