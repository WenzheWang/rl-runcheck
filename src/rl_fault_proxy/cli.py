"""Explicit plan, synthetic run, and evidence import commands."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from .backends import MockBackend
from .checks import assess
from .contracts import ContractError, load_json, validate_manifest
from .native_probe import import_native_probe
from .online_events import import_event_trace
from .verl_metrics import import_verl_metrics
from .verl_patch import render_patch
from .planner import make_plan
from .report import render_markdown
from .verification import verify_import, verify_events, verify_verl


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    prog = "rl-runcheck" if Path(sys.argv[0]).stem == "rl-runcheck" else "rl-fault-proxy"
    parser = argparse.ArgumentParser(prog=prog)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "assess"):
        cmd = commands.add_parser(name)
        cmd.add_argument("manifest")
        if name == "assess":
            cmd.add_argument("evidence")
        cmd.add_argument("--out", required=True, type=Path)
        if name == "run":
            cmd.add_argument("--scenario", choices=("healthy", "late_failure"), default="healthy")
    imported = commands.add_parser("import-probe")
    imported.add_argument("manifest")
    imported.add_argument("source_dir", type=Path)
    imported.add_argument("--spec", required=True, type=Path)
    imported.add_argument("--out", required=True, type=Path)
    verified = commands.add_parser("verify-import")
    verified.add_argument("bundle_dir", type=Path)
    verified.add_argument("--source-run-dir", required=True, type=Path)
    event_import = commands.add_parser("import-events")
    event_import.add_argument("manifest")
    event_import.add_argument("trace", type=Path)
    event_import.add_argument("--out", required=True, type=Path)
    event_verify = commands.add_parser("verify-events")
    event_verify.add_argument("bundle_dir", type=Path)
    event_verify.add_argument("--source-trace", required=True, type=Path)
    verl_import = commands.add_parser("import-verl")
    verl_import.add_argument("manifest")
    verl_import.add_argument("log", type=Path)
    verl_import.add_argument("--spec", required=True, type=Path)
    verl_import.add_argument("--out", required=True, type=Path)
    verl_verify = commands.add_parser("verify-verl")
    verl_verify.add_argument("bundle_dir", type=Path)
    verl_verify.add_argument("--source-log", required=True, type=Path)
    patch = commands.add_parser("prepare-verl-patch")
    patch.add_argument("source_root", type=Path)
    patch.add_argument("--out", required=True, type=Path)
    hf = commands.add_parser("run-hf-trial")
    hf.add_argument("model_path", type=Path)
    hf.add_argument("--out", required=True, type=Path)
    hf.add_argument("--device", choices=("cuda",), default="cuda")
    hf.add_argument("--steps", type=int, default=6)
    hf.add_argument("--seed", type=int, default=17)
    hf.add_argument("--keep-layers")
    hf.add_argument("--fault-step", type=int)
    study = commands.add_parser("run-study")
    study.add_argument("study_spec", type=Path)
    study.add_argument("--out", required=True, type=Path)
    study_verify = commands.add_parser("verify-study")
    study_verify.add_argument("bundle_dir", type=Path)
    study_verify.add_argument("--benchmark", action="store_true",
                              help="score the verified trials and select the next experiment")
    iteration = commands.add_parser("next-experiment", help="choose the next step from a frozen paired benchmark")
    for name in ("suite", "baseline", "candidate"):
        iteration.add_argument(name, type=Path)
    from .forward_loop import add_arguments as add_forward_arguments
    add_forward_arguments(commands.add_parser("rsi-forward", help="learn and reuse a diagnostic forward recipe from worker receipts"))
    iteration.add_argument("--workload-manifest", type=Path,
                           help="verify the frozen workload manifest bytes before recommending a target run")
    iteration.add_argument("--sacct", type=Path, help="Slurm accounting export for all attempts in both arms")
    iteration.add_argument("--attempt-map", type=Path, help="run IDs and exclusive parent jobs for both arms")
    probes = commands.add_parser("select-probes", help="find a low-cost detector on development cases")
    probes.add_argument("development", type=Path)
    probes.add_argument("--max-plans", type=int, default=4096)
    held = commands.add_parser("evaluate-probes", help="check the frozen detector on held-out groups")
    for name in ("development", "fit", "heldout"):
        held.add_argument(name, type=Path)
    account = commands.add_parser("allocation-cost", help="sum parent Slurm allocations including failed attempts")
    account.add_argument("sacct", type=Path)
    account.add_argument("job_ids", nargs="+")
    account.add_argument("--resource", default="gres/gpu")
    lifecycle = commands.add_parser("replay-verl-lifecycle", help="recompute RL updates and Slurm cost from observer traces")
    lifecycle.add_argument("evidence", type=Path)
    lifecycle.add_argument("--spec", required=True, type=Path)
    timing = commands.add_parser("score-diagnosis", help="score first correct localization and paired allocation cost")
    timing.add_argument("protocol", type=Path)
    timing.add_argument("submissions", type=Path)
    timing.add_argument("--sacct", type=Path)
    timing.add_argument("--resource", help="allocation resource (default: v2 protocol resource or gres/gpu)")
    layout = commands.add_parser("plan-layout", help="check role topology, proxy alignment and rank HBM assumptions")
    layout.add_argument("spec", type=Path)
    canary = commands.add_parser("check-launch", help="check one ordered and version-bound RL startup canary")
    canary.add_argument("spec", type=Path)
    canary.add_argument("trace", type=Path)
    layer_trace = commands.add_parser("check-layer-trace", help="localize divergence in a frozen layer trace")
    layer_trace.add_argument("spec", type=Path)
    layer_trace.add_argument("evidence", type=Path)
    layer_trace.add_argument("--prior", nargs=2, type=Path, metavar=("SPEC", "EVIDENCE"),
                             help="recheck a prior matched-input control to suggest a new replay")
    logprob_ablation = commands.add_parser("check-logprob-ablation", help="compare four fixed-token logprob arms")
    logprob_ablation.add_argument("observations", type=Path)
    weight_check = commands.add_parser("check-vllm-weight-update",
                                       help="audit vLLM weights and the first request versions")
    weight_check.add_argument("spec", type=Path)
    weight_check.add_argument("evidence", type=Path)
    launcher_update = commands.add_parser("check-launcher-update",
                                          help="audit a live rollout update and its Slurm parent receipt")
    launcher_update.add_argument("update_dir", type=Path)
    launcher_update.add_argument("--sacct", required=True, type=Path)
    launcher_update.add_argument("--job-id", required=True)
    launcher_update.add_argument("--previous-update", type=Path,
                                 help="verified adjacent update from the same parent and worker")
    launcher_capture = commands.add_parser(
        "inspect-launcher-capture", help="inspect local rollout capture files before Slurm settlement")
    launcher_capture.add_argument("capture_dir", type=Path)
    launcher_capture.add_argument("--job-id", required=True)
    attempt = commands.add_parser("audit-launcher-attempt",
                                  help="summarize saved replay inputs, rollout receipts and Slurm parent accounting")
    attempt.add_argument("attempt_dir", type=Path)
    attempt.add_argument("--job-id", required=True, help="decimal ID of the whole Slurm training parent")
    attempt.add_argument("--sacct", required=True, type=Path, help="archived parent accounting export")
    attempt.add_argument("--config", type=Path, help="saved effective configuration inside the attempt")
    attempt.add_argument("--checkpoint-ref", type=Path, help="saved checkpoint reference inside the attempt")
    attempt.add_argument("--replay", type=Path, help="saved rerun instructions inside the attempt")
    archive = commands.add_parser("check-rl-kernel-archive", help="recompute a pinned RL-Kernel paired archive")
    archive.add_argument("spec", type=Path)
    archive.add_argument("rounds", type=Path)
    archive.add_argument("validation", type=Path)
    dispatch = commands.add_parser("check-rl-kernel-dispatch", help="audit pinned RL-Kernel worker readbacks")
    dispatch.add_argument("spec", type=Path)
    dispatch.add_argument("readbacks", type=Path)
    performance = commands.add_parser("compare-performance", help="compare full RL update windows under quality gates")
    performance.add_argument("comparison", type=Path)
    operator = commands.add_parser("check-operator", help="compare a frozen operator's forward and required gradients")
    operator.add_argument("spec", type=Path)
    operator.add_argument("--exit-policy", choices=("report", "ci"), default="report",
                          help="ci: 10 on a numerical failure; default: 0 for any valid report")
    parity = commands.add_parser("import-parity", help="join an Inferact-style canary with a native scorer replay")
    parity.add_argument("canary", type=Path)
    parity.add_argument("scorer", type=Path)
    parity.add_argument("--audit-source", type=Path, help="explicit local audit.py for provenance comparison")
    replay = commands.add_parser("replay-example", help="replay a synthetic example or an explicit archived summary")
    replay.add_argument("case", choices=("critic-backend", "small-to-large"))
    replay.add_argument("--receipt", type=Path, help="explicit archived summary with the example's schema")
    from .diagnostic_evidence import add_arguments as add_diagnostic_arguments
    add_diagnostic_arguments(commands.add_parser("diagnose", help="check explicit diagnostic evidence"),
                             include_format=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "diagnose":
            from .diagnostic_evidence import diagnose, render_text
            result = diagnose(args)
            if args.format == "text":
                print(render_text(result))
            else:
                print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            if args.exit_policy == "report" or result["check_status"] in ("worker_observed", "canary_observed"):
                return 0
            return 10 if result["check_status"] == "blocked" else 20
        if args.command == "check-rl-kernel-archive":
            from .rl_kernel_archive import audit
            result = audit(args.rounds.read_bytes(), args.validation.read_bytes(), load_json(args.spec))
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return 0
        if args.command == "check-rl-kernel-dispatch":
            from .rl_kernel_dispatch import audit
            result = audit(load_json(args.spec), args.readbacks)
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return int(result["status"] != "verified")
        if args.command == "check-vllm-weight-update":
            from .vllm_weight_check import audit
            result = audit(load_json(args.spec), load_json(args.evidence))
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return int(result["status"] != "verified")
        if args.command == "check-launcher-update":
            from .launcher_update import audit
            result = audit(args.update_dir, args.sacct, args.job_id, previous_update_dir=args.previous_update)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return int(result["status"] != "verified")
        if args.command == "inspect-launcher-capture":
            from .launcher_inspection import inspect_capture
            result = inspect_capture(args.capture_dir, args.job_id)
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            if result["counts"]["invalid"]:
                return 2
            return int(result["counts"]["mismatch"] > 0)
        if args.command == "audit-launcher-attempt":
            from .launcher_attempt import audit_attempt
            result = audit_attempt(args.attempt_dir, args.job_id, args.sacct, config=args.config,
                                   checkpoint_ref=args.checkpoint_ref, replay=args.replay)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return {"complete": 0, "invalid": 10, "incomplete": 20}[result["status"]]
        if args.command == "check-layer-trace":
            from .layer_trace import audit
            prior = (load_json(args.prior[0]), load_json(args.prior[1])) if args.prior else None
            result = audit(load_json(args.spec), load_json(args.evidence), prior=prior)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0
        if args.command == "check-logprob-ablation":
            from .logprob_ablation import audit
            result = audit(load_json(args.observations))
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0
        if args.command == "rsi-forward":
            from .forward_loop import execute
            print(json.dumps(execute(args), ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0
        if args.command == "replay-verl-lifecycle":
            from .verl_lifecycle import replay
            result = replay(args.evidence, load_json(args.spec))
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return int(result["status"] != "complete")
        if args.command == "score-diagnosis":
            from .diagnosis_timing import score
            result = score(args.protocol.read_bytes(), args.submissions.read_bytes(),
                           args.sacct.read_bytes() if args.sacct else None, resource=args.resource)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0
        if args.command == "replay-example":
            from .replay_example import replay_critic_backend, replay_small_to_large
            load_case = replay_critic_backend if args.case == "critic-backend" else replay_small_to_large
            print(json.dumps(load_case(args.receipt), ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0
        if args.command == "check-operator":
            from .operator_gate import evaluate_operator
            result = evaluate_operator(load_json(args.spec))
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 10 if args.exit_policy == "ci" and result["status"] == "numerical_fail" else 0
        if args.command in ("plan-layout", "check-launch", "compare-performance", "import-parity"):
            if args.command == "plan-layout":
                from .rl_layout import plan_layout
                result = plan_layout(load_json(args.spec))
            elif args.command == "check-launch":
                from .launch_trace import audit_canary
                result = audit_canary(load_json(args.spec), load_json(args.trace))
            elif args.command == "import-parity":
                from .parity_bridge import import_files
                result = import_files(args.canary, args.scorer, audit_source=args.audit_source)
            else:
                from .rl_performance import compare
                result = compare(load_json(args.comparison))
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0
        if args.command in ("select-probes", "evaluate-probes", "allocation-cost"):
            from .allocation_cost import allocation_cost
            from .probe_search import evaluate, fit
            if args.command == "select-probes":
                result = fit(load_json(args.development), max_plans=args.max_plans)
            elif args.command == "evaluate-probes":
                result = evaluate(load_json(args.development), load_json(args.fit), load_json(args.heldout))
            else:
                result = allocation_cost(args.sacct.read_bytes(), args.job_ids, resource=args.resource)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0
        if args.command == "next-experiment":
            from .iteration import next_experiment
            result = next_experiment(load_json(args.suite), load_json(args.baseline), load_json(args.candidate),
                                     workload_manifest=args.workload_manifest, accounting_path=args.sacct,
                                     attempt_map=load_json(args.attempt_map) if args.attempt_map else None)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0
        if args.command == "run-hf-trial":
            from .hf_trial import run_trial
            keep = [int(v) for v in args.keep_layers.split(",")] if args.keep_layers is not None else None
            result = run_trial(args.model_path, args.out, device=args.device, steps=args.steps,
                               seed=args.seed, keep_layers=keep, fault_step=args.fault_step)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0
        if args.command in ("run-study", "verify-study"):
            from .study import run_study, verify_study
            result = (run_study(load_json(args.study_spec), args.out) if args.command == "run-study"
                      else verify_study(args.bundle_dir, benchmark=args.benchmark))
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0
        if args.command == "prepare-verl-patch":
            diff, _, receipt = render_patch(args.source_root)
            args.out.mkdir(parents=True, exist_ok=False)
            (args.out / "capture.patch").write_text(diff, encoding="utf-8")
            _write(args.out / "patch-receipt.json", receipt)
            print(f"prepared observation patch (source not modified): {args.out}")
            return 0
        if args.command == "verify-import":
            print(json.dumps(verify_import(args.bundle_dir, args.source_run_dir),
                             ensure_ascii=False, sort_keys=True))
            return 0
        if args.command == "verify-events":
            print(json.dumps(verify_events(args.bundle_dir, args.source_trace),
                             ensure_ascii=False, sort_keys=True))
            return 0
        if args.command == "verify-verl":
            print(json.dumps(verify_verl(args.bundle_dir, args.source_log),
                             ensure_ascii=False, sort_keys=True))
            return 0
        manifest = load_json(args.manifest)
        validate_manifest(manifest)
        plan = make_plan(manifest)
        evidence = None
        report = None
        receipt = None
        spec = None
        if args.command == "import-probe":
            if manifest["backend"] != "import":
                raise ContractError("import-probe requires backend=import")
            spec = load_json(args.spec)
            evidence, receipt = import_native_probe(manifest, args.source_dir, spec)
            report = assess(manifest, evidence)
        elif args.command == "import-events":
            if manifest["backend"] != "import":
                raise ContractError("import-events requires backend=import")
            evidence, receipt = import_event_trace(manifest, args.trace)
            report = assess(manifest, evidence)
        elif args.command == "import-verl":
            spec = load_json(args.spec)
            evidence, receipt = import_verl_metrics(manifest, args.log, spec)
            report = assess(manifest, evidence)
            report["limitations"].extend(receipt["limitations"])
        elif args.command == "run":
            evidence = MockBackend(args.scenario).execute(manifest)
            report = assess(manifest, evidence)
        elif args.command == "assess":
            evidence = load_json(args.evidence)
            report = assess(manifest, evidence)
        # Validate all inputs before creating output; mkdir is exclusive.
        args.out.mkdir(parents=True, exist_ok=False)
        _write(args.out / "manifest.json", manifest)
        _write(args.out / "plan.json", plan)
        if evidence is not None:
            _write(args.out / "evidence.json", evidence)
            _write(args.out / "report.json", report)
            (args.out / "report.md").write_text(render_markdown(report), encoding="utf-8")
        if receipt is not None:
            if args.command == "import-verl":
                _write(args.out / "verl-spec.json", spec)
                _write(args.out / "verl-receipt.json", receipt)
            elif args.command == "import-events":
                _write(args.out / "events-receipt.json", receipt)
            else:
                _write(args.out / "import-spec.json", spec)
                _write(args.out / "import-receipt.json", receipt)
        if report is None:
            print(f"planned: {args.out}")
            return 0
        print(f"{report['overall']} ({report['origin']}): {args.out}")
        return 1 if report["overall"] == "anomaly" else 0
    except (ContractError, OSError, ValueError, TypeError, OverflowError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
