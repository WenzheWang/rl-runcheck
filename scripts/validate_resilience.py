#!/usr/bin/env python3
"""Portable CPU regression and reproducible synthetic resilience evidence."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile

from validate_cpu import ROOT, source_identity


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
    identity = source_identity()
    (out / "source-identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    summary = {"scope": "CPU synthetic resilience and existing portable regression only",
               "source_sha256": identity["sha256"], "python": sys.version,
               "origin": "synthetic", "steps": [], "passed": False}
    cli = [sys.executable, "-m", "rl_fault_proxy.resilience"]

    def run(name, argv, expected=0):
        argv = [str(v) for v in argv]
        p = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True)
        (out / f"{name}.stdout.txt").write_text(p.stdout)
        (out / f"{name}.stderr.txt").write_text(p.stderr)
        summary["steps"].append({"name": name, "argv": argv, "expected_exit": expected, "actual_exit": p.returncode})
        if p.returncode != expected:
            raise RuntimeError(f"{name}: exit={p.returncode}, expected={expected}; inspect captured logs")
        return p

    try:
        unit = run("unittest", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
        match = re.search(r"Ran (\d+) tests?", unit.stderr)
        if match is None or int(match.group(1)) == 0:
            raise RuntimeError("no tests collected")
        summary["unit_tests"] = int(match.group(1))
        skipped = re.search(r"OK \(skipped=(\d+)\)", unit.stderr)
        summary["unit_skipped"] = int(skipped.group(1)) if skipped else 0
        run("campaign", cli + ["campaign", "--seeds", "8", "--out", out / "campaign"])
        campaign = json.loads((out / "campaign/campaign.json").read_text())
        if campaign["origin"] != "synthetic" or campaign["verdict"] != "pass":
            raise RuntimeError("campaign did not pass in its synthetic scope")
        summary["campaign_runs"] = len(campaign["runs"])
        for scenario, unsafe in (("stale_completion", "disable_fencing"), ("weight_interrupt", "publish_before_ack")):
            negative = out / f"negative-{unsafe}"
            run(f"negative-{unsafe}", cli + ["run", "--scenario", scenario, "--unsafe-test", unsafe, "--out", negative], expected=1)
            report = json.loads((negative / "report.json").read_text())
            if report["verdict"] != "anomaly" or report["unsafe"] != unsafe or not any(c["passed"] is False for c in report["checks"]):
                raise RuntimeError("negative control did not fail a behavioral invariant")
        run("replay", cli + ["replay", out / "campaign/domain_partition/seed-17", "--out", out / "replayed-domain"])
        summary["passed"] = True
    except Exception as exc:
        summary["error"] = str(exc)
        raise
    finally:
        (out / "validation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    archive = out.with_suffix(".tar.gz")
    with archive.open("xb") as target:
        with tarfile.open(fileobj=target, mode="w:gz") as packed:
            packed.add(out, arcname=out.name)
    summary["archive"] = str(archive)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
