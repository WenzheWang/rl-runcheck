#!/usr/bin/env python3
"""Reproducible CPU contract/CLI validation; optional isolated offline packaging.

Run on the CPU host selected by your environment policy. No hardware/model tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys
import tarfile


ROOT = Path(__file__).resolve().parents[1]
BF16_CASE = ROOT / "examples/bf16-rollout-reload"
MM_RELOAD_CASE = ROOT / "examples/vllm-mm-reload"
ASCEND_TP2_CASE = ROOT / "examples/ascend-tp2-weight-update"
KIMI_KDA_CASE = ROOT / "examples/kimi-k3-kda"
DIFFUSION_CASE = ROOT / "examples/diffusion-lora-reload"
DIFFUSION_CASE_FILES = ("README.md", "exit-code", "trace/pid-1001.jsonl", "trace/pid-2002.jsonl")
PAIRED_CASES = ("empty-ep-rank", "long-context-tail")
LOGPROB_CASE = ROOT / "examples/qwen3-fixed-token-ablation"
BUCKET_CASE = ROOT / "examples/autorlbench-bucket-sync"
BUCKET_CASE_FILES = ("README.md", "capture.py", "check.py", "receipt.json")
REQUEST_ADAPTER_CASE = ROOT / "examples/vllm-request-adapter"
A800_RESUME_CASE = ROOT / "examples/a800-resume-update"
A800_MB2_CASE = ROOT / "examples/a800-mb2-gradients"
A800_MB2_REPLAY_FILES = ("receipt.json", "summarize.py", "verify.py")
NATIVE_UPDATE_CASE = ROOT / "examples/a800-native-update"
NATIVE_UPDATE_REPLAYS = {
    "healthy": (0, "aligned"), "omitted_apply": (10, "mismatch"),
    "missing_readback": (20, "missing_evidence"), "repaired": (0, "aligned"),
}
ASCEND_SCHEDULER_CASE = ROOT / "examples/ascend-scheduler-abort"
ASCEND_MXFP8_CASE = ROOT / "examples/ascend-mxfp8-scale"
ASCEND_OPTIMIZER_GATE = ROOT / "examples/ascend-optimizer-gate"
ASCEND_GRPO_LAUNCHER = ROOT / "examples/ascend-grpo-launcher"
ASCEND_GRPO_LOSS_COHORT = ROOT / "examples/ascend-grpo-loss-cohort"


def source_identity():
    files = sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("src/**/*.json"), *ROOT.glob("tests/**/*.py"),
                    *ROOT.glob("examples/*.json"),
                    *ROOT.glob("examples/publication-roster/*.md"),
                    *ROOT.glob("examples/publication-roster/*.py"),
                    *ROOT.glob("examples/publication-roster/*.json"),
                    *ROOT.glob("examples/publication-roster/*/*.json"),
                    ROOT / "examples/rollout-receiver/README.md", ROOT / "examples/rollout-receiver/receipt.json",
                    ROOT / "examples/nccl-publication/README.md", ROOT / "examples/nccl-publication/receipt.json",
                    ROOT / "examples/checkpoint-publication/README.md",
                    ROOT / "examples/checkpoint-publication/receipt.json", ROOT / "examples/checkpoint-publication/pack.py",
                    BF16_CASE / "README.md", BF16_CASE / "capture.py",
                    BF16_CASE / "check.py", BF16_CASE / "public-receipt.json",
                    MM_RELOAD_CASE / "README.md", *MM_RELOAD_CASE.glob("*/vllm-mm-reload.json"),
                    ASCEND_TP2_CASE / "README.md", *ASCEND_TP2_CASE.glob("*.json"),
                    *(KIMI_KDA_CASE / name for name in ("provenance.json", "repaired.json", "stale.json")),
                    *(KIMI_KDA_CASE / name for name in ("capture_tp2_ipc.py", "runcheck_kimi_worker.py",
                                                       "check_tp2_ipc.py", "tp2-ipc.json", "tp2-ipc-provenance.json")),
                    KIMI_KDA_CASE / "tp2-rank-omission.json",
                    KIMI_KDA_CASE / "tp2-recovery.json",
                    *(DIFFUSION_CASE / name for name in DIFFUSION_CASE_FILES),
                    *(ROOT / "examples" / case / name for case in PAIRED_CASES for name in ("README.md", "check.py")),
                    ROOT / "examples/long-context-tail/capture_cptp.py",
                    *LOGPROB_CASE.glob("*.py"), LOGPROB_CASE / "README.md", LOGPROB_CASE / "receipt.json",
                    *(BUCKET_CASE / name for name in BUCKET_CASE_FILES),
                    *(REQUEST_ADAPTER_CASE / name for name in ("README.md", "capture_pissa.py",
                                                               "capture_reload.py", "capture_inflight.py", "healthy.json", "fault.json",
                                                               "repaired.json")),
                    *(REQUEST_ADAPTER_CASE / "reload" / f"{case}.json"
                      for case in ("healthy-a", "stale-a", "repaired-b")),
                    *REQUEST_ADAPTER_CASE.glob("inflight/*.json"),
                    REQUEST_ADAPTER_CASE / "async-keep.json",
                    A800_RESUME_CASE / "README.md", *A800_RESUME_CASE.glob("*.json"),
                    *(A800_MB2_CASE / name for name in ("README.md", *A800_MB2_REPLAY_FILES)),
                    NATIVE_UPDATE_CASE / "README.md", NATIVE_UPDATE_CASE / "spec.json",
                    *(NATIVE_UPDATE_CASE / f"{case}.json" for case in NATIVE_UPDATE_REPLAYS),
                    *(ASCEND_SCHEDULER_CASE / name for name in ("README.md", "receipt.json")),
                    *(ASCEND_MXFP8_CASE / name for name in ("README.md", "capture.py", "observed.json",
                                                          "check_tp2.py", "tp2-native.json")),
                    *(ASCEND_OPTIMIZER_GATE / name for name in ("README.md", "receipt.json")),
                    *(ASCEND_GRPO_LAUNCHER / name for name in ("README.md", "receipt.json")),
                    *(ASCEND_GRPO_LOSS_COHORT / name for name in ("README.md", "receipt.json",
                                                                        "tp2-admission.json", "tp2-late-admission.json")),
                    *ROOT.glob("docs/**/*.md"), *ROOT.glob("docs/**/*.svg"),
                    *ROOT.glob(".github/**/*.yml"), *ROOT.glob(".github/**/*.md"), *ROOT.glob(".gitignore"),
                    *ROOT.glob("scripts/**/*.py"), ROOT / "pyproject.toml", ROOT / "README.md",
                    ROOT / "LICENSE", ROOT / "MANIFEST.in", ROOT / "CONTRIBUTING.md", ROOT / "CHANGELOG.md", ROOT / "SECURITY.md"])
    records = [{"path": str(path.relative_to(ROOT)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in files]
    digest = hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"sha256": digest, "files": records}


def check_sdist(archive, identity):
    with tarfile.open(archive) as contents:
        files = {}
        for member in contents.getmembers():
            top, separator, name = member.name.partition("/")
            if not top or top in {".", ".."} or not (member.isfile() or member.isdir()):
                raise RuntimeError(f"invalid source distribution member: {member.name}")
            if not member.isfile():
                continue
            if not separator or name in files or posixpath.normpath(name) != name or name.startswith("../"):
                raise RuntimeError(f"invalid source distribution path: {member.name}")
            if name.startswith(("artifacts/", ".git/")) or name.endswith((".log", ".safetensors", ".pt")):
                raise RuntimeError(f"private artifact in source distribution: {name}")
            files[name] = member
        expected = {row["path"]: row["sha256"] for row in identity["files"]
                    if row["path"] != ".gitignore" and not row["path"].startswith(".github/")}
        setuptools_metadata = {"PKG-INFO", "setup.cfg"}
        setuptools_metadata.update(
            f"src/rl_fault_proxy.egg-info/{name}"
            for name in ("PKG-INFO", "SOURCES.txt", "dependency_links.txt", "entry_points.txt", "top_level.txt")
        )
        unexpected = files.keys() - expected.keys() - setuptools_metadata
        if unexpected:
            raise RuntimeError(f"undeclared source distribution files: {', '.join(sorted(unexpected))}")
        for name, digest in expected.items():
            if name not in files or hashlib.sha256(contents.extractfile(files[name]).read()).hexdigest() != digest:
                raise RuntimeError(f"source distribution did not preserve {name}")
            if not name.endswith(".md"):
                continue
            body = contents.extractfile(files[name]).read().decode("utf-8")
            for relative in re.findall(r"\]\(([^)#\s]+)", body):
                if "://" in relative or relative.startswith("mailto:"):
                    continue
                target = posixpath.normpath(posixpath.join(posixpath.dirname(name), relative))
                if target not in files:
                    raise RuntimeError(f"broken source distribution link: {name} -> {relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--package", action="store_true", help="build sdist and wheel offline, then install in isolation")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    identity = source_identity()
    (out / "source-identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    steps = []

    def run(name, argv, expected=0, child_env=None, workdir=ROOT):
        p = subprocess.run([str(v) for v in argv], cwd=workdir, env=child_env or env,
                           capture_output=True, text=True)
        (out / f"{name}.stdout.txt").write_text(p.stdout)
        (out / f"{name}.stderr.txt").write_text(p.stderr)
        steps.append({"name": name, "argv": [str(v) for v in argv],
                      "expected_exit": expected, "actual_exit": p.returncode})
        if p.returncode != expected:
            raise RuntimeError(f"{name}: exit {p.returncode}, expected {expected}; see captured logs")
        return p

    cli = [sys.executable, "-m", "rl_fault_proxy"]
    summary = {"scope": "CPU contracts, synthetic native JSON, online events, verl file logs, and optional packaging only",
               "source_sha256": identity["sha256"], "python": sys.version, "steps": steps}
    try:
        if shutil.which("git") is None:
            raise RuntimeError("git is required for the version-migration regression tests")
        summary["git"] = run("git-version", ["git", "--version"]).stdout.strip()
        unit = run("unittest", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
        match = re.search(r"Ran (\d+) tests?", unit.stderr)
        if match is None or int(match.group(1)) == 0:
            raise RuntimeError("unittest did not report a nonempty test collection")
        summary["unit_tests"] = int(match.group(1))
        skipped = re.search(r"OK \(skipped=(\d+)\)", unit.stderr)
        summary["unit_skipped"] = int(skipped.group(1)) if skipped else 0
        witness = run("source-a800-5390", [sys.executable, "-I", A800_MB2_CASE / "verify.py"])
        summary["a800_5390_witness"] = {"source": json.loads(witness.stdout)}
        mx_tp2 = run("ascend-native-mxfp8-tp2", [sys.executable, ASCEND_MXFP8_CASE / "check_tp2.py",
                                               ASCEND_MXFP8_CASE / "tp2-native.json"])
        summary["ascend_native_mxfp8_tp2"] = json.loads(mx_tp2.stdout)
        kimi_tp2 = KIMI_KDA_CASE / "tp2-ipc.json"
        kimi_check = [sys.executable, KIMI_KDA_CASE / "check_tp2_ipc.py"]
        replay = run("kimi-tp2-ipc", [*kimi_check, kimi_tp2, "--provenance",
                                    KIMI_KDA_CASE / "tp2-ipc-provenance.json"])
        summary["kimi_tp2_ipc"] = json.loads(replay.stdout)
        stale_tp2 = json.loads(kimi_tp2.read_bytes())
        rank_b, rank_c = (row["live"]["ranks"][1] for row in stale_tp2["rounds"])
        layer = next(iter(rank_b["layers"]))
        rank_c["layers"][layer]["derived_sha256"] = rank_b["layers"][layer]["derived_sha256"]
        stale_path = out / "kimi-tp2-stale-derived.json"
        stale_path.write_text(json.dumps(stale_tp2), encoding="utf-8")
        rejected = run("kimi-tp2-reject-stale-derived", [*kimi_check, stale_path], expected=1)
        if "packed weight mismatch" not in rejected.stderr:
            raise RuntimeError("Kimi TP2 replay accepted an old packed tensor or rejected it at the wrong stage")
        stale_source = json.loads(kimi_tp2.read_bytes())
        rank_b, rank_c = (row["live"]["ranks"][1] for row in stale_source["rounds"])
        old_digest = rank_b["layers"][layer]["source_sha256"]
        rank_c["layers"][layer]["source_sha256"] = old_digest
        stale_source["rounds"][1]["cold"]["ranks"][1]["layers"][layer]["source_sha256"] = old_digest
        stale_path = out / "kimi-tp2-reused-source.json"
        stale_path.write_text(json.dumps(stale_source), encoding="utf-8")
        rejected = run("kimi-tp2-reject-reused-source", [*kimi_check, stale_path], expected=1)
        if "reused the previous source_sha256" not in rejected.stderr:
            raise RuntimeError("Kimi TP2 replay accepted a repeated source in a purported new update")
        stale_request = json.loads(kimi_tp2.read_bytes())
        stale_request["rounds"][1]["live"]["requests"][0]["weight_versions"][0]["version"] = "kimi-b"
        stale_path = out / "kimi-tp2-stale-request.json"
        stale_path.write_text(json.dumps(stale_request), encoding="utf-8")
        rejected = run("kimi-tp2-reject-stale-request", [*kimi_check, stale_path], expected=1)
        if "unexpected native policy-version span" not in rejected.stderr:
            raise RuntimeError("Kimi TP2 replay accepted a stale request version or rejected it at the wrong stage")
        run("plan", cli + ["plan", ROOT / "examples/mock-healthy.json", "--out", out / "plan"])
        run("mock-healthy", cli + ["run", ROOT / "examples/mock-healthy.json", "--out", out / "mock-healthy"])
        run("mock-fault", cli + ["run", ROOT / "examples/mock-late-failure.json", "--scenario", "late_failure",
                                "--out", out / "mock-fault"], expected=1)
        bf16_receipt = BF16_CASE / "public-receipt.json"
        bf16_check = [sys.executable, BF16_CASE / "check.py"]
        bf16_replay = run("bf16-rollout-reload", bf16_check + [
            bf16_receipt, "--packet", out / "bf16-weight-reload-packet.json"
        ])
        bf16_result = json.loads(bf16_replay.stdout)
        if bf16_result["states"] != {"healthy": "aligned_weight", "fault": "stale_publication",
                                     "repaired": "aligned_weight"}:
            raise RuntimeError("BF16 reload case verdict mismatch")
        incomplete = json.loads(bf16_receipt.read_text())
        del incomplete["records"][1]["after_forward"]
        incomplete_receipt = out / "bf16-incomplete-receipt.json"
        incomplete_receipt.write_text(json.dumps(incomplete))
        incomplete_packet = out / "bf16-incomplete-packet.json"
        rejected = run("bf16-rollout-missing-readback", bf16_check + [
            incomplete_receipt, "--packet", incomplete_packet
        ], expected=2)
        if "after_forward" not in rejected.stderr or incomplete_packet.exists():
            raise RuntimeError("BF16 reload check did not reject the missing worker readback")
        for scenario, expected in (("healthy", 0), ("logprob_error", 1)):
            fixture, bundle = out / f"native-{scenario}", out / f"import-{scenario}"
            run(f"fixture-{scenario}", [sys.executable, "-m", "rl_fault_proxy.demo_probe", fixture,
                                       "--scenario", scenario])
            run(f"import-{scenario}", cli + ["import-probe", fixture / "manifest.json", fixture / "probe-run",
                  "--spec", fixture / "import-spec.json", "--out", bundle], expected=expected)
            run(f"verify-{scenario}", cli + ["verify-import", bundle, "--source-run-dir", fixture / "probe-run"])
            report = json.loads((bundle / "report.json").read_text())
            wanted = "uncovered" if scenario == "healthy" else "anomaly"
            if report["overall"] != wanted or report["origin"] != "synthetic":
                raise RuntimeError("synthetic native example verdict/origin mismatch")
            if report["cases"][-1]["verdict"] != "uncovered":
                raise RuntimeError("native numerical fixture incorrectly covered long online RL")
        # A paired negative control through the actual CLI, not just a helper.
        changed = out / "native-healthy/probe-run/summary.json"
        original = changed.read_bytes()
        changed.write_bytes(original + b" ")
        negative = run("verify-source-change-negative", cli + ["verify-import", out / "import-healthy",
                       "--source-run-dir", out / "native-healthy/probe-run"], expected=2)
        if "import bundle mismatch" not in negative.stderr:
            raise RuntimeError("negative control failed for an unexpected reason")
        changed.write_bytes(original)
        run("verify-restored-positive", cli + ["verify-import", out / "import-healthy",
            "--source-run-dir", out / "native-healthy/probe-run"])
        for scenario, expected in (("healthy", 0), ("late_nonfinite", 1), ("stale_policy", 1)):
            fixture, bundle = out / f"events-{scenario}", out / f"event-import-{scenario}"
            run(f"event-fixture-{scenario}", [sys.executable, "-m", "rl_fault_proxy.demo_events", fixture,
                                             "--scenario", scenario])
            run(f"event-import-{scenario}", cli + ["import-events", fixture / "manifest.json", fixture / "events.jsonl",
                                                   "--out", bundle], expected=expected)
            run(f"event-verify-{scenario}", cli + ["verify-events", bundle, "--source-trace", fixture / "events.jsonl"])
            report = json.loads((bundle / "report.json").read_text())
            if report["overall"] != ("uncovered" if scenario == "healthy" else "anomaly") or report["origin"] != "synthetic":
                raise RuntimeError("synthetic event verdict/origin mismatch")
            evidence = json.loads((bundle / "evidence.json").read_text())
            if scenario == "late_nonfinite":
                numeric = evidence["cases"]["numeric"]
                if numeric["exposure"]["optimizer_updates"] != 300 or max(numeric["metrics"]["train_nonfinite_count"]) != 1:
                    raise RuntimeError("late-fault exposure or detection mismatch")
        event_trace = out / "events-healthy/events.jsonl"
        event_original = event_trace.read_bytes()
        event_trace.write_bytes(event_original + b"\n")
        negative = run("event-source-negative", cli + ["verify-events", out / "event-import-healthy",
                       "--source-trace", event_trace], expected=2)
        if "event bundle mismatch" not in negative.stderr:
            raise RuntimeError("event negative control failed for an unexpected reason")
        event_trace.write_bytes(event_original)
        run("event-source-restored-positive", cli + ["verify-events", out / "event-import-healthy", "--source-trace", event_trace])
        for scenario, expected, verdict in (("healthy", 0, "uncovered"), ("late_gradient", 1, "anomaly"),
                                            ("null_gradient", 0, "unknown"), ("damaged_suffix", 0, "unknown")):
            fixture, bundle = out / f"verl-{scenario}", out / f"verl-import-{scenario}"
            run(f"verl-fixture-{scenario}", [sys.executable, "-m", "rl_fault_proxy.demo_verl", fixture,
                                             "--scenario", scenario])
            run(f"verl-import-{scenario}", cli + ["import-verl", fixture / "manifest.json", fixture / "metrics.jsonl",
                  "--spec", fixture / "verl-spec.json", "--out", bundle], expected=expected)
            run(f"verl-verify-{scenario}", cli + ["verify-verl", bundle, "--source-log", fixture / "metrics.jsonl"])
            report = json.loads((bundle / "report.json").read_text())
            evidence = json.loads((bundle / "evidence.json").read_text())
            if report["overall"] != verdict or report["origin"] != "synthetic":
                raise RuntimeError("synthetic verl verdict/origin mismatch")
            if any(record["exposure"] or "full_optimizer" in record["capabilities"] for record in evidence["cases"].values()):
                raise RuntimeError("verl aggregate logs incorrectly supplied optimizer exposure/coverage")
        verl_log = out / "verl-healthy/metrics.jsonl"
        verl_original = verl_log.read_bytes()
        verl_log.write_bytes(verl_original + b" ")
        negative = run("verl-source-negative", cli + ["verify-verl", out / "verl-import-healthy",
                       "--source-log", verl_log], expected=2)
        if "verl bundle mismatch" not in negative.stderr:
            raise RuntimeError("verl negative control failed for an unexpected reason")
        verl_log.write_bytes(verl_original)
        run("verl-source-restored-positive", cli + ["verify-verl", out / "verl-import-healthy", "--source-log", verl_log])
        if args.package:
            sdist_directory = out / "sdist"
            sdist_directory.mkdir()
            run("sdist", [sys.executable, "-c", "import sys; from setuptools.build_meta import build_sdist;"
                          "build_sdist(sys.argv[1])", sdist_directory])
            archives = list(sdist_directory.glob("*.tar.gz"))
            if len(archives) != 1:
                raise RuntimeError("expected one source distribution")
            archive = archives[0]
            check_sdist(archive, identity)
            summary["sdist"] = {"filename": archive.name, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
            witness_dir = out / "sdist-replay" / A800_MB2_CASE.name
            witness_dir.mkdir(parents=True)
            with tarfile.open(archive) as contents:
                for name in A800_MB2_REPLAY_FILES:
                    relative = f"examples/{A800_MB2_CASE.name}/{name}"
                    member = next(item for item in contents.getmembers() if item.name.partition("/")[2] == relative)
                    (witness_dir / name).write_bytes(contents.extractfile(member).read())
            witness = run("sdist-a800-5390", [sys.executable, "-I", witness_dir / "verify.py"], workdir=witness_dir)
            packaged_witness = json.loads(witness.stdout)
            if packaged_witness != summary["a800_5390_witness"]["source"]:
                raise RuntimeError("packaged 5390 witness replay differs from source")
            summary["a800_5390_witness"]["sdist"] = packaged_witness
            run("wheel", [sys.executable, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps",
                          "--no-index", "--wheel-dir", out / "wheels", archive])
            wheels = list((out / "wheels").glob("*.whl"))
            if len(wheels) != 1:
                raise RuntimeError("expected exactly one built wheel")
            target = out / "installed"
            run("install-target", [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                                   "--target", target, wheels[0]])
            installed_env = dict(os.environ, PYTHONPATH=str(target), PYTHONNOUSERSITE="1")
            workdir = out / "wheel-check"
            workdir.mkdir()
            entrypoint = target / "bin/rl-fault-proxy"
            run("installed-origin", [sys.executable, "-c",
                                     "from pathlib import Path; import sys, rl_fault_proxy;"
                                     "assert Path(rl_fault_proxy.__file__).resolve()"
                                     ".is_relative_to(Path(sys.argv[1]).resolve())",
                                     target], child_env=installed_env, workdir=workdir)
            run("installed-help", [entrypoint, "--help"], child_env=installed_env, workdir=workdir)
            run("installed-runcheck-capture-help",
                [target / "bin/rl-runcheck", "diagnose", "capture", "--help"],
                child_env=installed_env, workdir=workdir)
            native_replay_dir = workdir / NATIVE_UPDATE_CASE.name
            native_replay_dir.mkdir()
            with tarfile.open(archive) as contents:
                for name in ("spec.json", *(f"{case}.json" for case in NATIVE_UPDATE_REPLAYS)):
                    relative = f"examples/{NATIVE_UPDATE_CASE.name}/{name}"
                    member = next(item for item in contents.getmembers() if item.name.partition("/")[2] == relative)
                    (native_replay_dir / name).write_bytes(contents.extractfile(member).read())
            for case, (exit_code, outcome) in NATIVE_UPDATE_REPLAYS.items():
                replay = run(f"installed-native-update-{case}",
                             [target / "bin/rl-runcheck", "diagnose", "--exit-policy", "ci", "native-update",
                              native_replay_dir / "spec.json", native_replay_dir / f"{case}.json", "--case", case],
                             expected=exit_code, child_env=installed_env, workdir=workdir)
                if json.loads(replay.stdout)["native_update"]["outcome"] != outcome:
                    raise RuntimeError(f"installed native update replay disagrees for {case}")
            with tarfile.open(archive) as contents:
                replay_root = out / "sdist-replay"
                for relative in ("tests/test_grpo_worker_restart.py",
                                 "examples/publication-roster/a800-grpo-worker-restart.json",
                                 "examples/publication-roster/a800-first-loss-interruption.json",
                                 "examples/publication-roster/a800-all-ranks-unsealed-loss.json",
                                 "examples/publication-roster/a800-hard-exit-unsealed-loss.json"):
                    member = next(item for item in contents.getmembers() if item.name.partition("/")[2] == relative)
                    destination = replay_root / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(contents.extractfile(member).read())
            run("sdist-grpo-capture-and-installed-wheel",
                [sys.executable, replay_root / "tests/test_grpo_worker_restart.py",
                 "GrpoWorkerRestartTests.test_native_directory_capture",
                 "GrpoWorkerRestartTests.test_first_loss_interruption_archive",
                 "GrpoWorkerRestartTests.test_all_ranks_unsealed_first_loss",
                 "GrpoWorkerRestartTests.test_all_ranks_unsealed_archive",
                 "GrpoWorkerRestartTests.test_unsealed_native_stream_after_hard_exit",
                 "GrpoWorkerRestartTests.test_hard_exit_archive", "-v"],
                child_env=installed_env, workdir=workdir)
            with tarfile.open(archive) as contents:
                for case, expected in (("healthy", 0), ("fault", 10), ("missing", 20)):
                    relative = f"examples/vllm-mm-reload/{case}/vllm-mm-reload.json"
                    member = next(item for item in contents.getmembers() if item.name.partition("/")[2] == relative)
                    receipt = replay_root / relative
                    receipt.parent.mkdir(parents=True, exist_ok=True)
                    receipt.write_bytes(contents.extractfile(member).read())
                    run(f"sdist-mm-reload-{case}-installed-wheel",
                        [target / "bin/rl-runcheck", "diagnose", "--exit-policy", "ci", "capture", receipt.parent],
                        expected=expected, child_env=installed_env, workdir=workdir)
            failed_parent = workdir / "failed-parent.psv"
            failed_parent.write_text("JobIDRaw|State|ElapsedRaw|AllocTRES\n42|FAILED|17|gres/gpu=1\n",
                                     encoding="utf-8")
            attempt = run("installed-launcher-attempt-before-capture",
                          [target / "bin/rl-runcheck", "audit-launcher-attempt", workdir / "absent-attempt",
                           "--job-id", "42", "--sacct", failed_parent],
                          expected=20, child_env=installed_env, workdir=workdir)
            attempt_report = json.loads(attempt.stdout)
            if (attempt_report["status"], attempt_report["allocation"]["state"],
                    attempt_report["allocation"]["device_seconds"]) != ("incomplete", "FAILED", 17):
                raise RuntimeError("installed CLI did not retain the failed parent before the first capture")
            weight_spec = ROOT / "examples/vllm-weight-spec.json"
            weight_evidence = ROOT / "examples/vllm-weight-evidence.json"
            weight_check = [entrypoint, "check-vllm-weight-update", weight_spec]
            verified = run("installed-vllm-weight-update", weight_check + [weight_evidence],
                           child_env=installed_env, workdir=workdir)
            if json.loads(verified.stdout)["status"] != "verified":
                raise RuntimeError("installed CLI did not verify healthy vLLM evidence")
            stale = json.loads(weight_evidence.read_bytes())
            stale["requests"][0]["policy_version"] = "v0"
            stale_path = workdir / "synthetic-stale-vllm-request.json"
            stale_path.write_text(json.dumps(stale))
            rejected = run("installed-vllm-stale-request", weight_check + [stale_path], expected=1,
                           child_env=installed_env, workdir=workdir)
            if json.loads(rejected.stdout)["first_boundary"] != "requests":
                raise RuntimeError("installed CLI did not localize the stale vLLM request")
            layer_trace = [entrypoint, "check-layer-trace", ROOT / "examples/layer-trace-spec.json",
                           ROOT / "examples/layer-trace-evidence.json"]
            trace = run("installed-layer-trace", layer_trace, child_env=installed_env, workdir=workdir)
            if json.loads(trace.stdout)["status"] != "divergence_reproduced":
                raise RuntimeError("installed CLI did not reproduce the synthetic layer trace")
            multi = run("installed-multi-position-replay", [entrypoint, "check-layer-trace",
                        ROOT / "examples/layer-replay-spec.json", ROOT / "examples/layer-replay-evidence.json"],
                        child_env=installed_env, workdir=workdir)
            plan = json.loads(multi.stdout)
            if plan["next_probe"]["position"] != 3 or plan.get("runnable_probe", {}).get("position") != 7:
                raise RuntimeError("installed CLI did not preserve priority and select the other runnable position")
            ablation = run("installed-logprob-ablation",
                           [entrypoint, "check-logprob-ablation", LOGPROB_CASE / "receipt.json"],
                           child_env=installed_env, workdir=workdir)
            result = json.loads(ablation.stdout)
            if (result["position_count"] != 8
                    or result["arms"]["projection"]["decode_prefill"]["max_abs"] != 0.0
                    or result["comparisons"]["decode_actor"]["reductions"]["rmsnorm"]["mean_abs"] >= 0):
                raise RuntimeError("installed CLI did not reproduce the fixed-token ablation results")
            for case, healthy_status, fault_status, field, expected in (
                ("empty-ep-rank", "healthy", "fault_observed", "first_boundary", "dispatch.rank_1_participation"),
                ("long-context-tail", "pass", "fail", "tail_max_violation_position", 4095),
            ):
                example = workdir / f"{case}.py"
                with tarfile.open(archive) as contents:
                    suffix = f"/examples/{case}/check.py"
                    member = next(item for item in contents.getmembers() if item.name.endswith(suffix))
                    example.write_bytes(contents.extractfile(member).read())
                pair = run(f"sdist-{case}", [sys.executable, example], child_env=installed_env, workdir=workdir)
                result = json.loads(pair.stdout)
                if (result["healthy"]["status"], result["fault"]["status"], result["fault"][field]) != (
                    healthy_status, fault_status, expected,
                ):
                    raise RuntimeError(f"{case}: packaged control and fault do not match")
            example_dir = workdir / "diffusion-lora-reload"
            with tarfile.open(archive) as contents:
                for name in DIFFUSION_CASE_FILES:
                    suffix = f"/examples/{example_dir.name}/{name}"
                    member = next(item for item in contents.getmembers() if item.name.endswith(suffix))
                    destination = example_dir / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(contents.extractfile(member).read())
            diffusion_step = run(
                "installed-diffusion-step",
                [sys.executable, "-m", "rl_fault_proxy.diagnostic_evidence", "diffusion-step", example_dir],
                child_env=installed_env,
                workdir=workdir,
            )
            diffusion_report = json.loads(diffusion_step.stdout)
            if (diffusion_report.get("check_status"), diffusion_report.get("last_verified_stage")) != (
                "worker_observed", "rollout_consumption",
            ):
                raise RuntimeError("installed diffusion-step did not verify the synthetic rollout")
            for pattern in ("test_verl_lifecycle.py", "test_diagnosis_timing.py", "test_diagnostic_evidence.py",
                            "test_publication_roster.py"):
                run(f"installed-{pattern}", [sys.executable, "-m", "unittest", "discover", "-s", ROOT / "tests",
                    "-p", pattern, "-v"], child_env=installed_env, workdir=workdir)
            run("installed-evaluator-tests", [sys.executable, "-m", "unittest", "discover",
                                              "-s", ROOT / "tests", "-p", "test_heldout_once.py", "-v"],
                child_env=installed_env, workdir=workdir)
            for case, cost_field, cost in (
                ("critic-backend", "ppo_branch_allocated_gpu_seconds", 30),
                ("small-to-large", "gpu_seconds_for_four_trial_allocation", 60),
            ):
                replay = run(f"installed-replay-{case}", [entrypoint, "replay-example", case],
                             child_env=installed_env, workdir=workdir)
                report = json.loads(replay.stdout)
                if report["status"] != "synthetic_packet_consistent" or report[cost_field] != cost:
                    raise RuntimeError(f"{case}: unexpected bundled replay result")
            synthetic_case = ROOT / "src/rl_fault_proxy/data/critic_backend.json"
            changed = json.loads(synthetic_case.read_bytes())
            changed["preflight"]["baseline"]["matches"] = True
            changed_case = workdir / "contradictory-critic-receipt.json"
            changed_case.write_text(json.dumps(changed))
            negative = run("installed-synthetic-ppo-negative", [entrypoint, "replay-example",
                           "critic-backend", "--receipt", changed_case], expected=2,
                           child_env=installed_env, workdir=workdir)
            if "disagrees with observed call" not in negative.stderr:
                raise RuntimeError("synthetic PPO negative control failed for an unexpected reason")
            summary["wheel"] = {"filename": wheels[0].name,
                                "sha256": hashlib.sha256(wheels[0].read_bytes()).hexdigest()}
            run("installed-cli", [target / "bin/rl-fault-proxy", "verify-import", out / "import-healthy",
                                  "--source-run-dir", out / "native-healthy/probe-run"],
                child_env=installed_env, workdir=workdir)
            run("installed-events-cli", [target / "bin/rl-fault-proxy", "verify-events", out / "event-import-healthy",
                                         "--source-trace", out / "events-healthy/events.jsonl"],
                child_env=installed_env, workdir=workdir)
            run("installed-verl-cli", [target / "bin/rl-fault-proxy", "verify-verl", out / "verl-import-healthy",
                                       "--source-log", out / "verl-healthy/metrics.jsonl"],
                child_env=installed_env, workdir=workdir)
        if source_identity() != identity:
            raise RuntimeError("source changed during validation")
        summary["status"] = "passed"
    except Exception as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        (out / "validation-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "steps"}))


if __name__ == "__main__":
    main()
