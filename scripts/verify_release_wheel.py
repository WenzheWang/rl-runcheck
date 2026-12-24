#!/usr/bin/env python3
"""Validate one release wheel through its installed CLIs in a fresh offline venv."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import venv


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_RECEIPT = ROOT / "examples/bf16-rollout-reload/public-receipt.json"
CHECKPOINT_RECEIPT = ROOT / "examples/checkpoint-publication/receipt.json"
NCCL_RECEIPT = ROOT / "examples/nccl-publication/receipt.json"
RECEIVER_RECEIPT = ROOT / "examples/rollout-receiver/receipt.json"
ASCEND_TP2 = ROOT / "examples/ascend-tp2-weight-update"
KIMI_KDA = ROOT / "examples/kimi-k3-kda"
REQUEST_ADAPTER = ROOT / "examples/vllm-request-adapter"
ASYNC_KEEP = REQUEST_ADAPTER / "async-keep.json"
KDA_RANK_OMISSION = KIMI_KDA / "tp2-rank-omission.json"
KDA_RECOVERY = KIMI_KDA / "tp2-recovery.json"
QWEN_HCCL = ROOT / "examples/ascend-qwen-hccl.json"
QWEN_TP2_HCCL = ROOT / "examples/ascend-qwen-tp2-hccl.json"
ASCEND_OPTIMIZER_GATE = ROOT / "examples/ascend-optimizer-gate/receipt.json"
ASCEND_GRPO_LAUNCHER = ROOT / "examples/ascend-grpo-launcher/receipt.json"
ASCEND_GRPO_LOSS_COHORT = ROOT / "examples/ascend-grpo-loss-cohort/receipt.json"
ASCEND_GRPO_TP2_ADMISSION = ASCEND_GRPO_LOSS_COHORT.with_name("tp2-admission.json")
ASCEND_GRPO_TP2_LATE_ADMISSION = ASCEND_GRPO_LOSS_COHORT.with_name("tp2-late-admission.json")
A800_RESUME = ROOT / "examples/a800-resume-update"
A800_DP2_COUNTS = {"grpo": {"actor": {"0": 3756, "1": 3440}},
                   "ppo": {role: {"0": 2262, "1": 2280} for role in ("actor", "critic")}}
TP0 = "dp0:pp0:pcp0:tp0"
TP1 = "dp0:pp0:pcp0:tp1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_wheel(path: Path) -> Path:
    path = path.resolve()
    if path.is_dir():
        wheels = sorted(path.glob("*.whl"))
        if len(wheels) != 1:
            raise ValueError(f"--wheel directory must contain exactly one wheel, found {len(wheels)}")
        path = wheels[0]
    if not path.is_file() or path.suffix != ".whl":
        raise ValueError("--wheel must name a wheel file or a directory containing exactly one wheel")
    return path


def _expected_sha256(value: str | None) -> str | None:
    if value is None:
        return None
    candidate = Path(value)
    if candidate.is_file():
        value = candidate.read_text(encoding="utf-8").strip().split()[0]
    value = value.strip().lower()
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError("--sha256 must be a lowercase SHA-256 or a digest-file path")
    return value


def _entrypoint(venv_dir: Path, name: str) -> Path:
    scripts = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    candidates = [scripts / name]
    if os.name == "nt":
        candidates.insert(0, scripts / f"{name}.exe")
    match = next((candidate for candidate in candidates if candidate.is_file()), None)
    if match is None:
        raise RuntimeError(f"installed wheel did not provide the {name} entrypoint")
    return match


def _run(argv: list[Path | str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(value) for value in argv], cwd=cwd, env=env,
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )


def _ascend_cases(work: Path):
    def group_args(case, evidence=None):
        return ["vllm-weight-update-group", ASCEND_TP2 / f"{case}.spec.json",
                evidence if evidence is not None else ASCEND_TP2 / f"{case}.evidence.json"]

    repaired = ASCEND_TP2 / "repaired.evidence.json"
    missing = json.loads(repaired.read_text(encoding="utf-8"))
    del missing["ranks"][TP1]
    missing_path = work / "ascend-missing-rank.json"
    missing_path.write_text(json.dumps(missing), encoding="utf-8")

    # Healthy and repaired have the same bytes. The unchanged foreign receipt
    # must be rejected by update identity even when its weight hashes match.
    mixed = json.loads(repaired.read_text(encoding="utf-8"))
    healthy = json.loads((ASCEND_TP2 / "healthy.evidence.json").read_text(encoding="utf-8"))
    mixed["ranks"][TP1] = healthy["ranks"][TP1]
    mixed_path = work / "ascend-cross-update.json"
    mixed_path.write_text(json.dumps(mixed), encoding="utf-8")

    return [
        ("ascend_healthy", group_args("healthy"), "healthy", True, 0, "worker_observed", None),
        ("ascend_stale_rank1", group_args("stale-rank1"), "stale-rank1", True, 10, "blocked", None),
        ("ascend_repaired", group_args("repaired"), "repaired", True, 0, "worker_observed", None),
        ("ascend_missing_rank", group_args("repaired", missing_path), "missing-rank", True, 20, "awaiting_evidence", None),
        ("ascend_cross_update", group_args("repaired", mixed_path), "cross-update", True, 2, None, None),
        ("ascend_worker_skipped_rank1", group_args("worker-skipped-rank1"),
         "worker-skipped-rank1", True, 10, "blocked", None),
        ("ascend_stale_request", group_args("stale-request"),
         "stale-request", True, 10, "blocked", "requests"),
    ]


def _verify_group_report(case, result, report):
    if case == "cross-update":
        if report is not None or "foreign update" not in result.stderr:
            raise RuntimeError("cross-update evidence was not rejected on update identity")
        return
    expected_request_status = "blocked" if case == "stale-request" else "worker_observed"
    expected_request_boundary = {"stage": "requests", "kind": "failed_check"} if case == "stale-request" else None
    request_audit = report["engine_requests"]
    if (report["request_scope"], request_audit["check_status"], request_audit["observed_boundary"]) != (
        "engine", expected_request_status, expected_request_boundary,
    ):
        raise RuntimeError(f"{case}: unexpected engine-level request result")
    expected_missing = [TP1] if case == "missing-rank" else []
    expected_ranks = {TP0, TP1}.difference(expected_missing)
    if report["missing_ranks"] != expected_missing or set(report["rank_results"]) != expected_ranks:
        raise RuntimeError(f"{case}: incorrect declared-rank coverage")
    rank_stage = {"stale-rank1": "transfer", "worker-skipped-rank1": "worker"}.get(case)
    for rank, audit in report["rank_results"].items():
        expected_boundary = {"stage": rank_stage, "kind": "failed_check"} if rank == TP1 and rank_stage else None
        expected_status = "blocked" if expected_boundary else "worker_observed"
        if (audit["observed_boundary"], audit["check_status"]) != (expected_boundary, expected_status):
            raise RuntimeError(f"{case}: unexpected diagnosis at {rank}")


def _derived_state_cases(work: Path):
    stale = KIMI_KDA / "stale.json"
    repaired = KIMI_KDA / "repaired.json"
    missing = json.loads(repaired.read_text(encoding="utf-8"))
    del missing["active"]["digests"]["derived_weight_sha256"]
    missing_path = work / "kda-missing-derived.json"
    missing_path.write_text(json.dumps(missing), encoding="utf-8")

    foreign = json.loads(repaired.read_text(encoding="utf-8"))
    foreign["active"]["scope"]["update"] -= 1
    foreign_path = work / "kda-foreign-update.json"
    foreign_path.write_text(json.dumps(foreign), encoding="utf-8")
    return [
        ("kda_stale", ["derived-state", stale], "matches_previous_derived", True, 10, "blocked", "derived_state"),
        ("kda_repaired", ["derived-state", repaired], None, True, 0, "worker_observed", None),
        ("kda_missing_derived", ["derived-state", missing_path], "missing_evidence", True, 20,
         "awaiting_evidence", "derived_state"),
        ("kda_foreign_update", ["derived-state", foreign_path], "foreign", True, 2, None, None),
    ]


def _live_reload_cases(work: Path):
    """Materialize standard CLI receipts from the two hardware case bundles."""
    cases, expected_fields = [], {}
    streams = json.loads(ASYNC_KEEP.read_text(encoding="utf-8"))["arms"]
    seq_a, seq_b = ["A"] * 32, ["B"] * 32
    expected = {
        "fixed-a": (seq_a, ["A"] * 5),
        "fixed-b": (seq_b, ["B"] * 5),
        "cached-b": (seq_a, ["A"] * 5),
        "inplace-b": (["A"] * 4 + ["B"] * 28, ["B"] * 5),
    }
    for arm, lane_versions in expected.items():
        timeline = streams[arm]
        publication = timeline["publication_sequence"]
        old, new = (timeline["streams"][lane] for lane in ("old", "new"))
        old_seq, new_seq = old["forward_sequences"], new["forward_sequences"]
        if not (old_seq[1] < publication < old_seq[-1] and publication < new_seq[0]
                and sorted(set(old_seq) & set(new_seq)) == timeline["shared_forwards"]
                and timeline["shared_forwards"]):
            raise RuntimeError(f"{arm}: capture does not prove overlapping requests across publication")
        for lane, stream, versions in zip(("old", "new"), (old, new), lane_versions, strict=True):
            name = f"async_keep_{arm}_{lane}"
            payload = stream["receipt"]
            if len(stream["forward_sequences"]) != len(payload["tokens"]):
                raise RuntimeError(f"{name}: forward sequence and token counts disagree")
            path = work / f"{name}.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            failed = arm == "cached-b"
            cases.append((name, ["request-adapter-stream", path], arm, True, 10 if failed else 0,
                          "blocked" if failed else "worker_observed",
                          "worker_adapter_weights" if failed else None))
            first_failure = (4 if lane == "old" else 0) if failed else None
            expected_fields[name] = (first_failure, versions)
    def new_scores(arm):
        tokens = streams[arm]["streams"]["new"]["receipt"]["tokens"]
        return [(row["token_id"], row["logprob"]) for row in tokens]

    for captured, control in (("cached-b", "fixed-a"), ("inplace-b", "fixed-b")):
        if new_scores(captured) != new_scores(control):
            raise RuntimeError(f"{captured}: new-request scores do not match the fixed-version control")
    missing = streams["inplace-b"]["streams"]["old"]["receipt"]
    del missing["tokens"][4]["weights_sha256"]
    name = "async_keep_missing_weights"
    path = work / f"{name}.json"
    path.write_text(json.dumps(missing), encoding="utf-8")
    cases.append((name, ["request-adapter-stream", path], "missing", True, 20,
                  "awaiting_evidence", "worker_adapter_weights"))
    expected_fields[name] = (4, ["A"] * 4 + [None] + ["B"] * 27)

    matrix = json.loads(KDA_RANK_OMISSION.read_text(encoding="utf-8"))
    targets = {(rank, f"model.layers.{layer}.self_attn") for rank in (0, 1) for layer in range(3)}
    for arm in ("healthy", "omit-rank1", "repair"):
        captured = matrix["arms"][arm]
        components = captured["components"]
        observed = {(row["target"]["rank"], row["target"]["component"]) for row in components}
        expected_spans = [[{"version": "kimi-c", "start": 0, "end": 8}]] * 2
        if len(components) != len(targets) or observed != targets or captured["request_versions"] != expected_spans:
            raise RuntimeError(f"{arm}: incorrect TP2 component or request coverage")
        for row in components:
            rank, component = row["target"]["rank"], row["target"]["component"]
            target = rank == 1 and component == "model.layers.0.self_attn"
            layer = component.split(".")[2]
            name = f"kda_tp2_{arm}_rank{rank}_layer{layer}"
            path = work / f"{name}.json"
            path.write_text(json.dumps(row), encoding="utf-8")
            if arm == "omit-rank1" and not target:
                # The fault changes the shared engine response. This sibling
                # must still pass both rank-local weight checks.
                cases.append((name, ["derived-state", path], "digest_mismatch",
                              True, 10, "blocked", "fixed_input_output"))
            elif arm == "omit-rank1":
                cases.append((name, ["derived-state", path], "matches_previous_derived",
                              True, 10, "blocked", "derived_state"))
            else:
                cases.append((name, ["derived-state", path], None, True, 0, "worker_observed", None))
            expected_fields[name] = row["target"]
            if arm == "repair" and target:
                del row["active"]["digests"]["derived_weight_sha256"]
                missing_name = "kda_tp2_missing_rank1_layer0"
                missing_path = work / f"{missing_name}.json"
                missing_path.write_text(json.dumps(row), encoding="utf-8")
                cases.append((missing_name, ["derived-state", missing_path], "missing_evidence",
                              True, 20, "awaiting_evidence", "derived_state"))
                expected_fields[missing_name] = row["target"]
    trace = matrix["forced_trace"]
    cold, stale = trace["cold_c_logprobs"], trace["stale_rank1_logprobs"]
    if (len(trace["token_ids"]) != 8 or len(cold) != 8 or len(stale) != 8
            or trace["weight_versions"] != [{"version": "kimi-c", "start": 0, "end": 8}]
            or any(not math.isfinite(a) or not math.isfinite(b) or a == b for a, b in zip(cold, stale, strict=True))):
        raise RuntimeError("TP2 fixed trace does not preserve the eight scored tokens and their version")
    return cases, expected_fields


def _kimi_recovery_cases(work: Path, expected_fields: dict):
    bundle = json.loads(KDA_RECOVERY.read_text(encoding="utf-8"))
    hold = bundle["hold"]
    paused = {"is_paused": True, "is_sleeping": True}
    workers = [{"rank": rank, "same_process": True, "same_buffers": True} for rank in (0, 1)]
    if (hold["before_repack"] != paused or hold["after_repack"] != paused
            or hold["workers"] != workers or hold["blocked_before_resume"] is not True
            or min(hold["hold_to_wake_ns"], hold["wake_to_first_request_ns"]) <= 0):
        raise RuntimeError("Kimi recovery did not prove the same-worker hold before release")
    trace = bundle["trace"]
    c_span = [{"version": "kimi-c", "start": 0, "end": 8}]
    if (trace["weight_versions"] != c_span or bundle["request_versions"] != [c_span, c_span]
            or len(trace["token_ids"]) != 8 or len(trace["logprobs"]) != 8
            or trace["logprobs"] != bundle["cold_trace_logprobs"]
            or not all(math.isfinite(value) for value in trace["logprobs"])):
        raise RuntimeError("Kimi recovery did not restore its fixed trajectory and first request versions")
    states = bundle["states"]
    if states["healthy_b"] != states["cold_b"] or states["repaired_c"] != states["cold_c"]:
        raise RuntimeError("Kimi recovery weight readback did not match the cold loads")
    blocked = json.loads(json.dumps(states["repaired_c"]))
    for rank, row in enumerate(blocked):
        if row["rank"] != rank or set(row["layers"]) != {f"model.layers.{i}.self_attn" for i in range(3)}:
            raise RuntimeError("Kimi recovery component coverage is incomplete")
    component = "model.layers.0.self_attn"
    c_digest = blocked[1]["layers"][component]["derived_sha256"]
    b_digest = states["healthy_b"][1]["layers"][component]["derived_sha256"]
    blocked[1]["layers"][component]["derived_sha256"] = b_digest
    if len(blocked) != 2 or b_digest == c_digest or blocked != states["blocked_c"]:
        raise RuntimeError("Kimi blocked state does not isolate one stale derived buffer")
    diagnostics = bundle["diagnostics"]
    missing = json.loads(json.dumps(diagnostics["repaired"]))
    del missing["active"]["digests"]["derived_weight_sha256"]
    cases = []
    for arm, receipt, code, status, stage, reason in (
        ("healthy", diagnostics["healthy"], 0, "worker_observed", None, None),
        ("blocked", diagnostics["blocked"], 10, "blocked", "derived_state", "matches_previous_derived"),
        ("repaired", diagnostics["repaired"], 0, "worker_observed", None, None),
        ("missing", missing, 20, "awaiting_evidence", "derived_state", "missing_evidence"),
    ):
        name = f"kda_tp2_recovery_{arm}"
        if (receipt["target"]["rank"], receipt["target"]["component"]) != (1, component):
            raise RuntimeError(f"{name}: expected the affected rank and component")
        path = work / f"{name}.json"
        path.write_text(json.dumps(receipt), encoding="utf-8")
        cases.append((name, ["derived-state", path], reason, True, code, status, stage))
        expected_fields[name] = receipt["target"]
    return cases


def _qwen_hccl_cases(work: Path):
    bundle = json.loads(QWEN_HCCL.read_text(encoding="utf-8"))
    if (bundle["backend"], bundle["trainer_ranks"], bundle["rollout_ranks"]) != ("hccl", 1, 1):
        raise RuntimeError("Qwen HCCL fixture must bind a separate sender and one rollout rank")
    rounds = bundle["receipts"]
    if (len(rounds) != 2 or rounds[0]["cold_lm_head_sha256"] == rounds[1]["cold_lm_head_sha256"]
            or rounds[0]["cold_logprobs"] == rounds[1]["cold_logprobs"]):
        raise RuntimeError("Qwen HCCL updates do not have distinct cold controls")
    cases = []
    for num, receipt in enumerate(rounds, 1):
        spec, evidence = receipt["spec"], receipt["evidence"]
        version = f"qwen-hccl-{num}"
        sampled = evidence["ranks"][TP0]["worker"]["response"]["checksums"]
        tokens, scores = receipt["fixed_token_ids"], receipt["live_logprobs"]
        if (spec["policy_version"] != version or list(spec["ranks"]) != [TP0]
                or sampled != {f"{TP0}:lm_head.weight": receipt["cold_lm_head_sha256"]}
                or len(tokens) != 8 or len(scores) != 8 or not all(math.isfinite(score) for score in scores)
                or receipt["fixed_weight_versions"] != [{"version": version, "start": 0, "end": 8}]
                or scores != receipt["cold_logprobs"]):
            raise RuntimeError(f"{version}: wrong rank, source digest, or fixed-score evidence")
        name = f"qwen_hccl_{num}"
        spec_path = work / f"{name}.spec.json"
        evidence_path = work / f"{name}.evidence.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
        cases.append((name, ["vllm-weight-update-group", spec_path, evidence_path],
                      "healthy", True, 0, "worker_observed", None))
        if num == 2:
            evidence["engine_requests"] = []
            missing = work / f"{name}.missing-request.json"
            missing.write_text(json.dumps(evidence), encoding="utf-8")
            cases.append(("qwen_hccl_missing_request", ["vllm-weight-update-group", spec_path, missing],
                          "missing", True, 20, "awaiting_evidence", "requests"))
    return cases


def _qwen_tp2_hccl_cases(work: Path):
    bundle = json.loads(QWEN_TP2_HCCL.read_text(encoding="utf-8"))
    if (bundle["backend"], bundle["trainer_ranks"], bundle["rollout_ranks"]) != ("hccl", 1, 2):
        raise RuntimeError("Qwen TP2 HCCL needs a separate sender and two rollout ranks")
    if bundle["same_workers"] != [{"rank": rank, "continuous": True} for rank in (0, 1)]:
        raise RuntimeError("Qwen HCCL repair did not preserve each rollout worker")
    arms = bundle["arms"]
    if (arms["rank1_stale"]["cold_shards"] != arms["repaired"]["cold_shards"]
            or arms["rank1_stale"]["sender_full_sha256"] != arms["repaired"]["sender_full_sha256"]
            or arms["healthy"]["sender_full_sha256"] == arms["repaired"]["sender_full_sha256"]):
        raise RuntimeError("Qwen HCCL repair did not retransmit the same distinct weights")
    cases = []
    for arm in ("healthy", "rank1_stale", "repaired"):
        sampled = arms[arm]
        spec, evidence = sampled["spec"], sampled["evidence"]
        version = f"qwen-hccl-tp2-{arm}"
        blocked = arm == "rank1_stale"
        if spec["policy_version"] != version or set(spec["ranks"]) != {TP0, TP1}:
            raise RuntimeError(f"{version}: incorrect rollout rank or version coverage")
        for rank in (TP0, TP1):
            key = f"{rank}:lm_head.weight"
            observed = evidence["ranks"][rank]["worker"]["response"]["checksums"]
            omitted = blocked and rank == TP1
            expected = arms["healthy" if omitted else arm]["cold_shards"][rank]
            received = sampled["receive"][rank]
            if (observed != {key: expected} or received["omitted"] is not omitted
                    or received["full_sha256"] != sampled["sender_full_sha256"]
                    or received["shard_sha256"] != sampled["cold_shards"][rank]
                    or evidence["ranks"][rank]["transfer"]["checksums"] != {key: received["shard_sha256"]}):
                raise RuntimeError(f"{version}: incorrect native receive or active shard for {rank}")
        scores, cold = sampled["live_logprobs"], sampled["cold_logprobs"]
        if (len(sampled["fixed_token_ids"]) != 8 or len(scores) != 8 or len(cold) != 8
                or not all(math.isfinite(value) for value in scores + cold)
                or sampled["fixed_weight_versions"] != [{"version": version, "start": 0, "end": 8}]
                or (scores == cold) == blocked):
            raise RuntimeError(f"{version}: fixed trajectory or engine version does not match its expected control")
        name = f"qwen_tp2_hccl_{arm}"
        spec_path, evidence_path = (work / f"{name}.{kind}.json" for kind in ("spec", "evidence"))
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
        cases.append((name, ["vllm-weight-update-group", spec_path, evidence_path], arm,
                      True, 10 if blocked else 0, "blocked" if blocked else "worker_observed", None))
        if arm == "repaired":
            for missing, field in (("rank", "ranks"), ("request", "engine_requests")):
                partial = dict(evidence)
                partial[field] = {TP0: evidence["ranks"][TP0]} if missing == "rank" else []
                path = work / f"{name}.missing-{missing}.json"
                path.write_text(json.dumps(partial), encoding="utf-8")
                cases.append((f"qwen_tp2_hccl_missing_{missing}", ["vllm-weight-update-group", spec_path, path],
                              f"missing-{missing}", True, 20, "awaiting_evidence",
                              "requests" if missing == "request" else None))
    return cases


def _verify_qwen_tp2_hccl_report(case, report):
    ranks = report["rank_results"]
    expected_ranks = {TP0} if case == "missing-rank" else {TP0, TP1}
    if set(ranks) != expected_ranks or report["missing_ranks"] != ([TP1] if case == "missing-rank" else []):
        raise RuntimeError("Qwen TP2 HCCL report has incorrect rank coverage")
    for rank, observed in ranks.items():
        stale = case == "rank1_stale" and rank == TP1
        status = "blocked" if stale else "worker_observed"
        boundary = {"stage": "worker", "kind": "failed_check"} if stale else None
        if (observed["check_status"], observed["observed_boundary"]) != (status, boundary):
            raise RuntimeError(f"Qwen TP2 HCCL {case}: incorrect check result at {rank}")
    request_gap = case == "missing-request"
    engine = {"check_status": "awaiting_evidence" if request_gap else "worker_observed",
              "observed_boundary": {"stage": "requests", "kind": "missing_evidence"} if request_gap else None}
    if report["engine_requests"] != engine:
        raise RuntimeError("Qwen TP2 HCCL report did not account for the first request")


def _ascend_optimizer_gate_cases(work: Path):
    receipt = json.loads(ASCEND_OPTIMIZER_GATE.read_text(encoding="utf-8"))
    if (receipt["status"], receipt["backend"], receipt["trainer_ranks"], receipt["rollout_ranks"],
            receipt["optimizer"]["optimizer_steps"]) != ("passed", "hccl", 1, 2, 1):
        raise RuntimeError("Ascend optimizer gate requires one optimizer step and a TP2 HCCL rollout")
    before, after = receipt["head_before"], receipt["head_after"]
    if any(old == new for old, new in zip(before["shards"], after["shards"], strict=True)):
        raise RuntimeError("The optimizer step did not change both exported BF16 shards")
    cold = receipt["cold"]["B"]
    if receipt["cold"]["A"]["forced_logprobs"] == cold["forced_logprobs"]:
        raise RuntimeError("The fixed trajectory cannot distinguish the two cold controls")
    cases = []
    outcomes = {
        "healthy": (0, "worker_observed"),
        "rank1_stale": (10, "blocked"),
        "missing_rank1": (20, "awaiting_evidence"),
        "repaired": (0, "worker_observed"),
    }
    for arm, (code, status) in outcomes.items():
        row = receipt["rows"][arm]
        if row["gate"]["allowed"] != (code == 0) or row["expected"] != after:
            raise RuntimeError(f"{arm}: decision and expected optimizer output do not match")
        if code:
            probe = row["blocked_probe"]
            if ((probe["http_status"], probe["engine_paused"], probe["engine_reason"])
                    != (503, True, "engine_paused") or probe["tokens_after"] != probe["tokens_before"]
                    or row["evidence"]["engine_requests"]):
                raise RuntimeError(f"{arm}: paused request did not prove zero generated tokens")
        else:
            first = row["first_request"]
            if (row["pre_resume_tokens"] != 0 or len(first["tokens"]) != 8
                    or len(first["forced_token_ids"]) != 8 or len(first["forced_logprobs"]) != 8
                    or not all(math.isfinite(score) for score in first["forced_logprobs"])
                    or first["forced_token_ids"] != cold["forced_token_ids"]
                    or first["forced_logprobs"] != cold["forced_logprobs"]
                    or first["forced_weight_versions"] != [
                        {"version": row["next_version"], "start": 0, "end": 8}]
                    or [rank["sha256"] for rank in row["active"]] != after["shards"]):
                raise RuntimeError(f"{arm}: first request or cold comparison does not match")
        name = f"ascend_optimizer_gate_{arm}"
        paths = []
        for field in ("spec", "evidence"):
            path = work / f"{name}.{field}.json"
            path.write_text(json.dumps(row[field]), encoding="utf-8")
            paths.append(path)
        cases.append((name, ["vllm-weight-update-group", *paths], arm, True, code, status, None))
    return cases


def _verify_ascend_optimizer_gate_report(arm, report):
    missing = [TP1] if arm == "missing_rank1" else []
    if report["missing_ranks"] != missing or set(report["rank_results"]) != {TP0, TP1}.difference(missing):
        raise RuntimeError(f"{arm}: the optimizer gate report has incorrect rank coverage")
    for rank, observed in report["rank_results"].items():
        stale = arm == "rank1_stale" and rank == TP1
        expected = ("blocked", {"stage": "worker", "kind": "failed_check"}) if stale else (
            "worker_observed", None)
        if (observed["check_status"], observed["observed_boundary"]) != expected:
            raise RuntimeError(f"{arm}: incorrect optimizer gate result for {rank}")
    expected_request = "awaiting_evidence" if arm in ("rank1_stale", "missing_rank1") else "worker_observed"
    if report["engine_requests"]["check_status"] != expected_request:
        raise RuntimeError(f"{arm}: the archived engine request result does not match")


def _resume_update_cases(work: Path):
    grpo = A800_RESUME / "grpo.json"
    ppo = A800_RESUME / "ppo.json"
    dp2_grpo = A800_RESUME / "dp2-grpo.json"
    dp2_ppo = A800_RESUME / "dp2-ppo.json"
    asynchronous = A800_RESUME / "async-synthetic.json"
    late = A800_RESUME / "late-synthetic.json"
    abort = A800_RESUME / "abort-synthetic.json"
    abort_timeout = A800_RESUME / "abort-timeout-synthetic.json"
    pause_canceled = A800_RESUME / "pause-canceled-synthetic.json"
    engine_abort = ROOT / "examples/ascend-scheduler-abort/receipt.json"

    loss_cohort = json.loads(ASCEND_GRPO_LOSS_COHORT.read_text(encoding="utf-8"))

    def cohort_mutation(name, arm, change, stage):
        mutated = json.loads(json.dumps(loss_cohort))
        change(mutated["arms"][arm]["receipt"])
        path = work / f"resume-{name}.json"
        path.write_text(json.dumps(mutated), encoding="utf-8")
        return (f"resume_{name}", ["resume-update", path], name, True, 10, "blocked", stage)

    def change_loss_fingerprint(receipt):
        loss = next(row for row in receipt["resume"] if row["event"] == "worker_policy_loss")
        digest = loss["loss_input_sha256"][0]
        loss["loss_input_sha256"][0] = ("0" if digest[0] != "0" else "1") + digest[1:]

    def change_restored_readback(receipt):
        controlled = next(row for row in receipt["resume"] if row["event"] == "controlled_old_readback")
        controlled["restored"]["active"]["sha256"] = controlled["old_source"]["sha256"]

    def mutation(name, source, stage, change, *, missing=False):
        receipt = json.loads(source.read_text(encoding="utf-8"))
        change(receipt)
        path = work / f"resume-{name}.json"
        path.write_text(json.dumps(receipt), encoding="utf-8")
        return (f"resume_{name}", ["resume-update", path], name, True,
                20 if missing else 10, "awaiting_evidence" if missing else "blocked", stage)

    def duplicate(receipt):
        ids = receipt["commit"]["sample_ids"]
        ids[-1] = ids[0]

    def repeat_admission(receipt):
        rows = receipt["rollout_admission"]["rows"]
        rows.append(dict(rows[0], event_id="repeat-p1"))

    def remove_updated_publisher(receipt):
        events = receipt["resume"]
        expected = next(row for row in events
                        if row["event"] == "publisher_expected" and row.get("update") == 2)
        events.remove(expected)

    def change_updated_receiver_digest(receipt):
        applied = next(row for row in receipt["resume"]
                       if row["event"] == "receiver_apply_returned" and row.get("update") == 2
                       and row["rank"] == 0)
        sample = applied["sample"]
        digest = sample["sha256"]
        sample["sha256"] = ("0" if digest[0] != "0" else "1") + digest[1:]

    def add_conflicting_later_loss_readback(receipt):
        first, second, *_ = [row for row in receipt["resume"] if row["event"] == "native_generate_admitted"
                             and row["policy_step"] == 1]
        second["worker_snapshots"] = json.loads(json.dumps(first["worker_snapshots"]))
        second["worker_snapshots"][0]["active"]["sha256"] = "0" * 64

    invalid = json.loads(asynchronous.read_text(encoding="utf-8"))
    rows = invalid["rollout_admission"]["rows"]
    rows.append(dict(rows[0]))
    invalid_path = work / "resume-async-invalid.json"
    invalid_path.write_text(json.dumps(invalid), encoding="utf-8")

    def repair_late(receipt):
        receipt["late_delivery"]["outcome"] = "rejected_consumed"
        receipt["queue"]["after"] = [{"wave": 0, "update": 3, "origin_update": 2, "present": {}}]
        for i, row in enumerate(receipt["worker_loss"]["rows"]):
            row["trajectory_id"] = f"fresh-{i}"
            row["payload_digest"] = f"fresh-payload-{i}"

    repaired_late = json.loads(late.read_text(encoding="utf-8"))
    repair_late(repaired_late)
    repaired_late_path = work / "resume-late-repaired.json"
    repaired_late_path.write_text(json.dumps(repaired_late), encoding="utf-8")

    return [
        ("resume_grpo_loss_cohort", ["resume-update", ASCEND_GRPO_LOSS_COHORT],
         "grpo-loss-cohort", True, 0, "worker_observed", None),
        cohort_mutation("grpo_loss_cohort_inputs", "missing_readback", change_loss_fingerprint, "cohort_inputs"),
        cohort_mutation("grpo_loss_cohort_restoration", "old_weight", change_restored_readback, "release_gate"),
        ("resume_owned_abort", ["resume-update", abort], "owned-abort", True, 0, "worker_observed", None),
        ("resume_engine_abort", ["resume-update", engine_abort], "engine-abort", True, 0, "worker_observed", None),
        ("resume_grpo_launcher", ["resume-update", ASCEND_GRPO_LAUNCHER],
         "grpo-launcher", True, 0, "worker_observed", None),
        mutation("grpo_launcher_missing_publisher", ASCEND_GRPO_LAUNCHER, "updated_publication",
                 remove_updated_publisher, missing=True),
        mutation("grpo_launcher_receiver_conflict", ASCEND_GRPO_LAUNCHER, "updated_publication",
                 change_updated_receiver_digest),
        mutation("grpo_launcher_later_readback_conflict", ASCEND_GRPO_LAUNCHER, "worker_loss",
                 add_conflicting_later_loss_readback),
        mutation("engine_missing_scheduler", engine_abort, "scheduler_terminal",
                 lambda r: r.pop("scheduler_terminal"), missing=True),
        mutation("engine_foreign_scheduler", engine_abort, "scheduler_terminal",
                 lambda r: r["scheduler_terminal"].update(request_sha256="b" * 64)),
        mutation("engine_foreign_run", engine_abort, "first_after_resume",
                 lambda r: r["first_after_resume"].update(run_id="foreign-run")),
        mutation("engine_incomplete_first_request", engine_abort, "first_after_resume",
                 lambda r: r["first_after_resume"].update(logprobs=3)),
        ("resume_abort_timeout", ["resume-update", abort_timeout], "abort-timeout", True, 10, "blocked",
         "abort_submission"),
        ("resume_pause_canceled", ["resume-update", pause_canceled], "pause-canceled", True, 10, "blocked", "pause"),
        mutation("abort_missing_scheduler", abort, "scheduler_terminal",
                 lambda r: r.pop("scheduler_terminal"), missing=True),
        mutation("abort_foreign_scheduler", abort, "scheduler_terminal",
                 lambda r: r["scheduler_terminal"].update(request_sha256="b" * 64)),
        ("resume_late_fault", ["resume-update", late], "late-fault", True, 10, "blocked", "queue"),
        ("resume_late_repair", ["resume-update", repaired_late_path],
         "late-repair", True, 0, "worker_observed", None),
        mutation("late_missing_loss", repaired_late_path, "worker_loss",
                 lambda r: r.pop("worker_loss"), missing=True),
        ("resume_async", ["resume-update", asynchronous], "async", True, 0, "worker_observed", None),
        ("resume_async_invalid", ["resume-update", invalid_path], "async-invalid", False, 2, None, None),
        mutation("async_duplicate_admission", asynchronous, "rollout_admission", repeat_admission),
        mutation("async_missing_loss", asynchronous, "worker_loss",
                 lambda r: r.pop("worker_loss"), missing=True),
        ("resume_grpo", ["resume-update", grpo], "grpo", True, 0, "worker_observed", None),
        ("resume_ppo", ["resume-update", ppo], "ppo", True, 0, "worker_observed", None),
        mutation("duplicate", grpo, "commit", duplicate),
        mutation("policy", grpo, "rollout", lambda r: r["rollout"][0].update(policy_end=49)),
        mutation("checkpoint", ppo, "restore", lambda r: r["restore"].update(checkpoint_id="wrong-checkpoint")),
        mutation("mask", ppo, "worker_loss",
                 lambda r: r["worker"]["critic"][0]["rows"][0].update(loss_mask="wrong-mask")),
        mutation("denominator", grpo, "worker_loss",
                 lambda r: r["worker"]["actor"][0].update(denominator=6743)),
        mutation("committed_usage", ppo, "commit",
                 lambda r: next(iter(r["commit"]["usage"].values())).update(active_ranges=[])),
        mutation("missing", ppo, "worker_loss", lambda r: r["worker"].pop("critic"), missing=True),
        mutation("missing_ref", grpo, "worker_loss",
                 lambda r: r["worker"]["actor"][0]["rows"][0]["fields"].pop("ref_log_prob"), missing=True),
        ("resume_dp2_grpo", ["resume-update", dp2_grpo], "grpo", True, 0, "worker_observed", None),
        ("resume_dp2_ppo", ["resume-update", dp2_ppo], "ppo", True, 0, "worker_observed", None),
        ("resume_dp2_duplicate", ["resume-update", A800_RESUME / "dp2-grpo-duplicate.json"],
         "dp2-duplicate", True, 10, "blocked", "worker_loss"),
        mutation("dp2_local_denominator", dp2_grpo, "worker_loss",
                 lambda r: r["resumed"]["worker"]["actor"]["1"].update(denominators=[3440, 7196, 7196, 7196])),
        mutation("dp2_missing_critic_rank", dp2_ppo, "worker_loss",
                 lambda r: r["resumed"]["worker"]["critic"].pop("1"), missing=True),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path,
                        help="wheel file, or directory containing exactly one wheel")
    parser.add_argument("--out", required=True, type=Path, help="new evidence directory")
    parser.add_argument("--sha256", help="expected lowercase digest or digest-file path")
    args = parser.parse_args()

    wheel = _resolve_wheel(args.wheel)
    expected_digest = _expected_sha256(args.sha256)
    actual_digest = _sha256(wheel)
    if expected_digest is not None and actual_digest != expected_digest:
        parser.error(f"wheel SHA-256 mismatch: expected {expected_digest}, observed {actual_digest}")
    if not PUBLIC_RECEIPT.is_file():
        parser.error(f"checked-out public receipt is missing: {PUBLIC_RECEIPT}")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    reports = out / "reports"
    reports.mkdir()
    logs = out / "logs"
    logs.mkdir()
    summary: dict[str, object] = {
        "schema": "rl-runcheck-release-wheel-validation/v1",
        "status": "running",
        "wheel": {"filename": wheel.name, "sha256": actual_digest, "expected_sha256": expected_digest},
        "python": {"version": sys.version, "executable": sys.executable, "implementation": platform.python_implementation()},
        "platform": {"platform": platform.platform(), "system": platform.system(),
                     "release": platform.release(), "machine": platform.machine()},
        "public_receipt": {"path": str(PUBLIC_RECEIPT.relative_to(ROOT)), "sha256": _sha256(PUBLIC_RECEIPT)},
        "ascend_tp2_receipts": {path.name: _sha256(path) for path in sorted(ASCEND_TP2.glob("*.json"))},
        "kimi_kda_receipts": {path.name: _sha256(path) for path in sorted(KIMI_KDA.glob("*.json"))},
        "async_keep_receipt_sha256": _sha256(ASYNC_KEEP),
        "qwen_hccl_receipt_sha256": _sha256(QWEN_HCCL),
        "qwen_tp2_hccl_receipt_sha256": _sha256(QWEN_TP2_HCCL),
        "ascend_optimizer_gate_receipt_sha256": _sha256(ASCEND_OPTIMIZER_GATE),
        "a800_resume_receipts": {path.stem: _sha256(path) for path in sorted(A800_RESUME.glob("*.json"))},
        "ascend_grpo_loss_cohort_receipt_sha256": _sha256(ASCEND_GRPO_LOSS_COHORT),
        "install": {"offline": True, "no_dependencies": True, "isolated_venv": True},
        "cases": [],
    }

    try:
        with tempfile.TemporaryDirectory(prefix="rl-runcheck-wheel-") as temporary:
            temporary_path = Path(temporary)
            venv_dir = temporary_path / "venv"
            work = temporary_path / "work"
            work.mkdir()
            venv.EnvBuilder(with_pip=True, clear=True).create(venv_dir)
            venv_python = _entrypoint(venv_dir, "python")
            child_env = dict(os.environ)
            child_env.pop("PYTHONPATH", None)
            child_env.pop("PYTHONHOME", None)
            child_env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")

            install = _run([venv_python, "-m", "pip", "install", "--no-index", "--no-deps", wheel],
                           cwd=work, env=child_env)
            (logs / "install.stdout.txt").write_text(install.stdout, encoding="utf-8")
            (logs / "install.stderr.txt").write_text(install.stderr, encoding="utf-8")
            if install.returncode != 0:
                raise RuntimeError(f"offline wheel install exited {install.returncode}")
            runcheck = _entrypoint(venv_dir, "rl-runcheck")
            historical = _entrypoint(venv_dir, "rl-fault-proxy")

            isolation_code = (
                "import json, pathlib, sys, rl_fault_proxy; "
                "origin=pathlib.Path(rl_fault_proxy.__file__).resolve(); "
                "prefix=pathlib.Path(sys.prefix).resolve(); "
                "assert sys.prefix != sys.base_prefix; "
                "assert origin.is_relative_to(prefix); "
                "print(json.dumps({'module_origin': str(origin), 'venv_prefix': str(prefix), "
                "'base_prefix': sys.base_prefix, 'user_site_enabled': __import__('site').ENABLE_USER_SITE}))"
            )
            isolation = _run([venv_python, "-I", "-c", isolation_code], cwd=work, env=child_env)
            if isolation.returncode != 0:
                raise RuntimeError(f"installed-package isolation check exited {isolation.returncode}: {isolation.stderr.strip()}")
            summary["isolation"] = json.loads(isolation.stdout)

            tp2_tests = ROOT / "tests/test_grpo_loss_cohort.py"
            tp2 = _run([venv_python, "-I", tp2_tests, "TP2GateTests", "TP2LateGateTests", "-v"], cwd=work, env=child_env)
            (logs / "ascend-grpo-tp2.stdout.txt").write_text(tp2.stdout, encoding="utf-8")
            (logs / "ascend-grpo-tp2.stderr.txt").write_text(tp2.stderr, encoding="utf-8")
            count = re.search(r"^Ran ([1-9]\d*) tests? in ", tp2.stderr, re.MULTILINE)
            if tp2.returncode != 0 or count is None or not tp2.stderr.rstrip().endswith("\nOK"):
                raise RuntimeError("installed Ascend GRPO TP2 replay did not pass without skips")
            summary["ascend_grpo_tp2_replay"] = {
                "tests": int(count.group(1)),
                "fixture_sha256": _sha256(ASCEND_GRPO_TP2_ADMISSION),
                "late_fixture_sha256": _sha256(ASCEND_GRPO_TP2_LATE_ADMISSION),
            }

            restart_test = ROOT / "tests/test_grpo_worker_restart.py"
            restart_test_name = "GrpoWorkerRestartTests.test_native_directory_capture"
            interruption_test = "GrpoWorkerRestartTests.test_first_loss_interruption_archive"
            all_ranks_test = "GrpoWorkerRestartTests.test_all_ranks_unsealed_first_loss"
            all_ranks_archive = "GrpoWorkerRestartTests.test_all_ranks_unsealed_archive"
            hard_exit_test = "GrpoWorkerRestartTests.test_unsealed_native_stream_after_hard_exit"
            hard_exit_archive = "GrpoWorkerRestartTests.test_hard_exit_archive"
            native_directory = _run([venv_python, "-I", restart_test, restart_test_name, interruption_test,
                                     all_ranks_test, all_ranks_archive, hard_exit_test, hard_exit_archive, "-v"],
                                    cwd=work, env=child_env)
            (logs / "native-restart-directory.stderr.txt").write_text(native_directory.stderr, encoding="utf-8")
            if (native_directory.returncode != 0 or "Ran 6 tests in " not in native_directory.stderr
                    or not native_directory.stderr.rstrip().endswith("\nOK")):
                raise RuntimeError("installed GRPO restart directory test did not pass without skips")
            summary["grpo_restart_directory_test"] = restart_test_name
            summary["grpo_first_loss_interruption_test"] = interruption_test
            summary["grpo_all_ranks_partial_loss_test"] = all_ranks_test
            summary["grpo_all_ranks_partial_loss_archive"] = all_ranks_archive
            summary["grpo_hard_exit_stream_test"] = hard_exit_test
            summary["grpo_hard_exit_archive"] = hard_exit_archive

            for label, executable in (("runcheck", runcheck), ("historical_alias", historical)):
                help_result = _run([executable, "--help"], cwd=work, env=child_env)
                (logs / f"{label}-help.stdout.txt").write_text(help_result.stdout, encoding="utf-8")
                (logs / f"{label}-help.stderr.txt").write_text(help_result.stderr, encoding="utf-8")
                if help_result.returncode != 0:
                    raise RuntimeError(f"{label} --help exited {help_result.returncode}")

            incomplete = json.loads(PUBLIC_RECEIPT.read_text(encoding="utf-8"))
            fault = next(row for row in incomplete["records"] if row.get("case") == "fault")
            del fault["sent_sha256"]
            incomplete_path = work / "missing-sent-sha256.json"
            incomplete_path.write_text(json.dumps(incomplete, separators=(",", ":")) + "\n", encoding="utf-8")
            malformed_path = work / "malformed.json"
            malformed_path.write_text('{"schema":', encoding="utf-8")

            cases = [
                ("healthy_ci", PUBLIC_RECEIPT, "healthy", True, 0, "worker_observed", None),
                ("fault_ci", PUBLIC_RECEIPT, "fault", True, 10, "blocked", "publication"),
                ("repaired_ci", PUBLIC_RECEIPT, "repaired", True, 0, "worker_observed", None),
                ("missing_ci", incomplete_path, "fault", True, 20, "awaiting_evidence", "publication"),
                ("malformed_ci", malformed_path, "fault", True, 2, None, None),
                ("fault_default", PUBLIC_RECEIPT, "fault", False, 0, "blocked", "publication"),
            ]
            cases = [(name, ["bf16-reload", receipt, "--case", case], case, ci_policy, code, status, boundary)
                     for name, receipt, case, ci_policy, code, status, boundary in cases]
            invalid_receiver = json.loads(RECEIVER_RECEIPT.read_text(encoding="utf-8"))
            invalid_receiver["negative"]["old_after_commit"]["after"]["labels"]["engine"] = "another"
            invalid_receiver_path = work / "receiver-counter-series.json"
            invalid_receiver_path.write_text(json.dumps(invalid_receiver), encoding="utf-8")
            cases += [
                (f"receiver_{name}", ["receiver-admission", receipt, "--case", case], case,
                 ci_policy, code, status, boundary)
                for name, receipt, case, ci_policy, code, status, boundary in (
                    ("healthy", RECEIVER_RECEIPT, "healthy", True, 0, "worker_observed", None),
                    ("stale", RECEIVER_RECEIPT, "old_after_commit", True, 10, "blocked", "receiver_admission"),
                    ("repaired", RECEIVER_RECEIPT, "repaired", True, 0, "worker_observed", None),
                    ("missing", RECEIVER_RECEIPT, "missing_readback", True, 20, "awaiting_evidence", "worker_readback"),
                    ("invalid", invalid_receiver_path, "old_after_commit", True, 2, None, None),
                    ("default_exit", RECEIVER_RECEIPT, "old_after_commit", False, 0, "blocked", "receiver_admission"),
                )
            ]
            missing_nccl = json.loads(NCCL_RECEIPT.read_text(encoding="utf-8"))
            del missing_nccl["epochs"]["3"]["receivers"]["1"]["active"]
            missing_nccl_path = work / "nccl-missing-readback.json"
            missing_nccl_path.write_text(json.dumps(missing_nccl), encoding="utf-8")
            cases += [
                (f"nccl_publication_{name}", ["nccl-publication", receipt, "--epoch", str(epoch)], name,
                 True, code, status, boundary)
                for name, receipt, epoch, code, status, boundary in (
                    ("pause", NCCL_RECEIPT, 1, 10, "blocked", "pause"),
                    ("ipc", NCCL_RECEIPT, 2, 10, "blocked", "cuda_ipc"),
                    ("repaired", NCCL_RECEIPT, 3, 0, "worker_observed", None),
                    ("missing", missing_nccl_path, 3, 20, "awaiting_evidence", "receipt"),
                )
            ]
            checkpoint = json.loads(CHECKPOINT_RECEIPT.read_text(encoding="utf-8"))
            del checkpoint["first"]["execution"]["1"]
            missing_checkpoint = work / "checkpoint-missing-rank.json"
            missing_checkpoint.write_text(json.dumps(checkpoint), encoding="utf-8")
            invalid_checkpoint = json.loads(CHECKPOINT_RECEIPT.read_text(encoding="utf-8"))
            invalid_checkpoint["first"]["execution"]["1"]["step"] += 1
            invalid_checkpoint_path = work / "checkpoint-cross-update.json"
            invalid_checkpoint_path.write_text(json.dumps(invalid_checkpoint), encoding="utf-8")
            cases += [
                (f"checkpoint_publication_{name}", ["checkpoint-publication", receipt, "--case", case],
                 case, True, code, status, stage)
                for name, receipt, case, code, status, stage in (
                    ("blocked", CHECKPOINT_RECEIPT, "blocked", 10, "blocked", "worker_readback"),
                    ("repaired", CHECKPOINT_RECEIPT, "repaired", 0, "worker_observed", None),
                    ("missing", missing_checkpoint, "repaired", 20, "awaiting_evidence", "receipt"),
                    ("cross_update", invalid_checkpoint_path, "repaired", 2, None, None),
                )
            ]
            cases += _ascend_cases(work)
            cases += _derived_state_cases(work)
            adapter_missing = json.loads((REQUEST_ADAPTER / "repaired.json").read_text(encoding="utf-8"))
            del adapter_missing["execution"]
            adapter_missing_path = work / "adapter-missing-worker.json"
            adapter_missing_path.write_text(json.dumps(adapter_missing), encoding="utf-8")
            cases += [
                ("adapter_healthy", ["request-adapter", REQUEST_ADAPTER / "healthy.json"], "healthy",
                 True, 0, "worker_observed", None),
                ("adapter_fault", ["request-adapter", REQUEST_ADAPTER / "fault.json"], "fault",
                 True, 10, "blocked", "request_adapter"),
                ("adapter_repaired", ["request-adapter", REQUEST_ADAPTER / "repaired.json"], "repaired",
                 True, 0, "worker_observed", None),
                ("adapter_missing_worker", ["request-adapter", adapter_missing_path], "missing",
                 True, 20, "awaiting_evidence", "worker_adapter"),
            ]
            reload_examples = REQUEST_ADAPTER / "reload"
            reload_missing = json.loads((reload_examples / "repaired-b.json").read_text(encoding="utf-8"))
            del reload_missing["execution_weights"]
            reload_missing_path = work / "reload-missing-worker-weights.json"
            reload_missing_path.write_text(json.dumps(reload_missing), encoding="utf-8")
            cases += [
                ("reload_healthy_a", ["request-adapter", reload_examples / "healthy-a.json"], "reload_healthy",
                 True, 0, "worker_observed", None),
                ("reload_stale_a", ["request-adapter", reload_examples / "stale-a.json"], "reload_stale",
                 True, 10, "blocked", "worker_adapter_weights"),
                ("reload_repaired_b", ["request-adapter", reload_examples / "repaired-b.json"], "reload_repaired",
                 True, 0, "worker_observed", None),
                ("reload_missing_weights", ["request-adapter", reload_missing_path], "reload_missing",
                 True, 20, "awaiting_evidence", "worker_adapter_weights"),
            ]
            inflight = REQUEST_ADAPTER / "inflight"
            partial = json.loads((inflight / "repaired-b.json").read_text(encoding="utf-8"))
            partial["tokens"] = partial["tokens"][:2]
            partial_path = work / "inflight-partial.json"
            partial_path.write_text(json.dumps(partial), encoding="utf-8")
            cases += [
                (f"inflight_{arm}", ["request-adapter-stream", inflight / f"{arm}.json"], arm,
                 True, 10 if arm == "stale-a" else 0, "blocked" if arm == "stale-a" else "worker_observed",
                 "worker_adapter_weights" if arm == "stale-a" else None)
                for arm in ("fixed-a", "stale-a", "repaired-b", "evict-reload-b")
            ]
            cases.append(("inflight_partial", ["request-adapter-stream", partial_path], "partial",
                          True, 20, "awaiting_evidence", "token_coverage"))
            live_cases, live_expected = _live_reload_cases(work)
            cases += live_cases
            cases += _kimi_recovery_cases(work, live_expected)
            cases += _qwen_hccl_cases(work)
            cases += _qwen_tp2_hccl_cases(work)
            cases += _ascend_optimizer_gate_cases(work)
            cases += _resume_update_cases(work)
            cases += [
                (f"resume_grpo_tp2_{case}", ["resume-update", ASCEND_GRPO_TP2_ADMISSION, "--case", case],
                 case, True, code, status, "worker_readback" if code else None)
                for case, code, status in (
                    ("healthy", 0, "worker_observed"), ("stale", 10, "blocked"),
                    ("missing", 20, "awaiting_evidence"), ("repaired", 0, "worker_observed"),
                )
            ]
            roster_expectations = {}
            roster_counts = {
                "healthy": {}, "stale_weight": {"stale": 1},
                "old_receipt": {"foreign": 1, "missing": 1}, "old_worker": {"wrong_worker": 1},
                "missing": {"missing": 1}, "cross_replica": {"duplicate": 1, "missing": 1}, "repaired": {},
            }
            for platform_name, tp in (("a800", 2), ("ascend", 4)):
                for case, issues in roster_counts.items():
                    code = 20 if case == "missing" else 10 if issues else 0
                    path = ROOT / "examples" / "publication-roster" / platform_name / f"{case}.json"
                    status = {0: "worker_observed", 10: "blocked", 20: "awaiting_evidence"}[code]
                    name = f"publication_roster_{platform_name}_{case}"
                    roster_expectations[name] = (tp, issues, _sha256(path))
                    cases.append((name, ["publication-roster", path], case, True, code, status,
                                  "publication_readback" if code else None))
            recovery_path = ROOT / "examples/publication-roster/coordinator-recovery.json"
            cases.append(("publication_roster_coordinator_recovery", ["publication-roster", recovery_path],
                          "a800-coordinator-recovery", True, 0, "worker_observed", None))
            native_path = recovery_path.with_name("coordinator-native-grpo.json")
            native = json.loads(native_path.read_text(encoding="utf-8"))
            cases.append(("coordinator_grpo_native", ["publication-roster", native_path],
                          "native", True, 0, "worker_observed", None))
            for case, changes, code, status, boundary in (
                ("leaked_token", {"generated_tokens_while_held": 1}, 10, "blocked", "paused_rollout"),
                ("old_policy", {"first_reply_policy": native["policy_before"]}, 10, "blocked", "first_request_after_resume"),
                ("missing_loss", {"first_reply_actor_loss_matches": None}, 20, "awaiting_evidence", "worker_loss"),
            ):
                counterexample = work / f"coordinator-grpo-{case}.json"
                counterexample.write_text(json.dumps(dict(native, **changes)), encoding="utf-8")
                cases.append((f"coordinator_grpo_{case}", ["publication-roster", counterexample],
                              case, True, code, status, boundary))
            omission_path = recovery_path.with_name("a800-grpo-apply-omission.json")
            omission = json.loads(omission_path.read_text(encoding="utf-8"))
            cases.append(("grpo_apply_omission", ["publication-roster", omission_path],
                          "apply-omission", True, 0, "worker_observed", None))
            for label, value, code, status, boundary in (
                ("stale", 1, 10, "blocked", "stale_weight_rejection"),
                ("missing", None, 20, "awaiting_evidence", "missing_readback_rejection"),
            ):
                counterexample = work / f"grpo-omission-{label}.json"
                changed = dict(omission)
                changed["blocked"] = {**omission["blocked"], label: {
                    **omission["blocked"][label], "generated_tokens": value,
                }}
                counterexample.write_text(json.dumps(changed), encoding="utf-8")
                cases.append((f"grpo_apply_omission_{label}", ["publication-roster", counterexample],
                              label, True, code, status, boundary))
            replica_path = recovery_path.with_name("a800-grpo-two-replica.json")
            replica_archive = json.loads(replica_path.read_text(encoding="utf-8"))
            cases.append(("grpo_replica_gate", ["publication-roster", replica_path],
                          "two-replica", True, 0, "worker_observed", None))
            for label, first_replies, code, status, stage in (
                ("missing_reply", replica_archive["first_replies"][:1], 20,
                 "awaiting_evidence", "first_request_after_resume"),
                ("duplicate_loss", [dict(row, actual_loss_matches=2)
                                    for row in replica_archive["first_replies"]], 10, "blocked", "worker_loss"),
            ):
                target = work / f"grpo-replica-{label}.json"
                target.write_text(json.dumps(dict(replica_archive, first_replies=first_replies)), encoding="utf-8")
                cases.append((f"grpo_replica_gate_{label}", ["publication-roster", target],
                              label, True, code, status, stage))
            restart_path = recovery_path.with_name("a800-grpo-worker-restart.json")
            cases.append(("grpo_worker_restart", ["publication-roster", restart_path],
                          "worker-restart", True, 0, "worker_observed", None))
            for label, code, status, stage in (
                ("late_accepted", 10, "blocked", "late_worker_rejection"),
                ("missing_counters", 20, "awaiting_evidence", "held_after_late_receipt"),
                ("repeat_loss", 10, "blocked", "worker_loss"),
            ):
                archive = json.loads(restart_path.read_text(encoding="utf-8"))
                recovery = archive["recovery"]
                if label == "late_accepted":
                    recovery["gates"][1]["restart"]["late_accepted_ranks"] = [0, 1]
                elif label == "missing_counters":
                    recovery["holds"]["late"][1].pop("counter_after")
                else:
                    rows = recovery["first_batch_loss_rows"]
                    rows.append(rows[0])
                target = work / f"grpo-worker-restart-{label}.json"
                target.write_text(json.dumps(archive), encoding="utf-8")
                cases.append((f"grpo_worker_restart_{label}", ["publication-roster", target],
                              label, True, code, status, stage))
            ascend_scale_path = recovery_path.with_name("ascend-replica-scale.json")
            cases.append(("ascend_tp2_replica_scale", ["publication-roster", ascend_scale_path],
                          "scale", True, 0, "worker_observed", None))
            for label, code, status, stage in (
                ("leak", 10, "blocked", "stale_weight_hold"),
                ("missing", 20, "awaiting_evidence", "recovered_replica_requests"),
            ):
                archive = json.loads(ascend_scale_path.read_text(encoding="utf-8"))
                if label == "leak":
                    archive["arms"][1]["stale"]["requests"][3]["delivered_tokens"] = 1
                else:
                    archive["arms"][1]["repaired"]["readbacks"].pop()
                target = work / f"ascend-tp2-scale-{label}.json"
                target.write_text(json.dumps(archive), encoding="utf-8")
                cases.append((f"ascend_tp2_scale_{label}", ["publication-roster", target],
                              label, True, code, status, stage))
            for label, code, status, stage in (
                ("healthy", 0, "worker_observed", None),
                ("fault", 10, "blocked", "first_request"),
                ("missing", 20, "awaiting_evidence", "encoder_cache_reset"),
            ):
                path = ROOT / "examples/vllm-mm-reload" / label
                cases.append((f"mm_reload_{label}", ["capture", path], label, True, code, status, stage))
            for name, arguments, case, ci_policy, expected_exit, expected_status, expected_boundary in cases:
                command: list[Path | str] = [runcheck, "diagnose"]
                if ci_policy:
                    command += ["--exit-policy", "ci"]
                command += arguments
                result = _run(command, cwd=work, env=child_env)
                (logs / f"{name}.stdout.txt").write_text(result.stdout, encoding="utf-8")
                (logs / f"{name}.stderr.txt").write_text(result.stderr, encoding="utf-8")
                report = None
                status = None
                boundary = None
                if result.stdout.strip():
                    try:
                        report = json.loads(result.stdout)
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(f"{name}: stdout was not one JSON report") from exc
                    status = report.get("check_status")
                    observed = report.get("observed_boundary")
                    boundary = observed.get("stage") if isinstance(observed, dict) else None
                    (reports / f"{name}.json").write_text(
                        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                    )
                observation = {
                    "name": name,
                    "case": case,
                    "exit_policy": "ci" if ci_policy else "report",
                    "expected": {"exit": expected_exit, "check_status": expected_status,
                                 "observed_boundary_stage": expected_boundary},
                    "observed": {"exit": result.returncode, "check_status": status,
                                 "observed_boundary_stage": boundary},
                    "report": f"reports/{name}.json" if report is not None else None,
                    "stdout_log": f"logs/{name}.stdout.txt",
                    "stderr_log": f"logs/{name}.stderr.txt",
                }
                summary["cases"].append(observation)  # type: ignore[union-attr]
                if (result.returncode, status, boundary) != (expected_exit, expected_status, expected_boundary):
                    raise RuntimeError(
                        f"{name}: observed exit/status/boundary {(result.returncode, status, boundary)!r}, "
                        f"expected {(expected_exit, expected_status, expected_boundary)!r}"
                    )
                if name.startswith("resume_grpo_tp2_"):
                    admission = report["tp2_admission"]
                    if (report["case"], admission["update"], admission["stale_ranks"], admission["missing_ranks"]) != (
                            case, 1, [1] if case == "stale" else [], [1] if case == "missing" else []):
                        raise RuntimeError(f"{name}: incorrect TP2 case, update or affected rank")
                    if admission["before_admission"] != {
                            "engine_requests": 0, "generated_tokens": 0, "delivered_tokens": 0}:
                        raise RuntimeError(f"{name}: archived admission counters disagree")
                if name in roster_expectations:
                    tp, issues, digest = roster_expectations[name]
                    roster = report["publication_roster"]
                    locations = {reason: {"replica": 0 if reason == "duplicate" else 1, "tp_rank": tp - 1}
                                 for reason in issues}
                    if (roster["expected_slots"] != 2 * tp or roster["first"] != locations
                            or {key: value for key, value in roster["counts"].items() if value} != issues
                            or report["source_sha256"]["receipt"] != digest):
                        raise RuntimeError(f"{name}: rank coverage or receipt identity differs")
                if name == "publication_roster_coordinator_recovery":
                    recovery = report["coordinator_recovery"]
                    totals = recovery["completed_device_projections"]
                    if (report["source_sha256"]["receipt"] != _sha256(recovery_path)
                            or recovery["declared_slots"] != 4 or recovery["rl_tokens"] != "not_measured"
                            or report["stale_publication"]["counts"]["foreign"] != 4
                            or report["fresh_publication"]["verdict"] != "verified"
                            or totals["before_crash"] != totals["after_stale_rejection"]
                            or totals["after_fresh_readback"] - totals["after_stale_rejection"] != 4):
                        raise RuntimeError("archived coordinator recovery disagrees with the device receipt")
                if name == "grpo_worker_restart":
                    restart = report["grpo_worker_restart"]
                    if (report["source_sha256"]["receipt"] != _sha256(restart_path)
                            or report["last_verified_stage"] != "device_time"
                            or restart["late_accepted_ranks"] != [0]
                            or restart["total_card_seconds"] != 4944
                            or any(batch["matched_exactly_once"] != 32
                                   for batch in restart["first_policy_batch"].values())):
                        raise RuntimeError("Native GRPO worker restart differs from the paired receipt")
                if name == "ascend_tp2_replica_scale":
                    scale = report["ascend_replica_scale"]
                    if (report["source_sha256"]["receipt"] != _sha256(ascend_scale_path)
                            or report["last_verified_stage"] != "device_time"
                            or [arm["replicas"] for arm in scale["arms"]] != [2, 4]
                            or [len(arm["repaired"]["readbacks"]) for arm in scale["arms"]] != [2, 4]
                            or len(scale["accounting"]["failed_attempts"]) != 2):
                        raise RuntimeError("Ascend TP2 replica scale replay disagrees with the archived summary")
                if name == "grpo_replica_gate":
                    measured = report["grpo_replica_gate"]
                    if (report["source_sha256"]["receipt"] != _sha256(replica_path)
                            or report["last_verified_stage"] != "worker_loss"
                            or measured["stale"]["generated_by_replica"] != [0, 0]
                            or measured["missing"]["delivered_by_replica"] != [0, 0]
                            or [row["tokens"] for row in measured["first_replies"]] != [170, 116]):
                        raise RuntimeError("TP2 replica gate replay disagrees with the archived summary")
                if name == "grpo_apply_omission":
                    observed = report["grpo_apply_omission"]
                    if (report["source_sha256"]["receipt"] != _sha256(omission_path)
                            or report["last_verified_stage"] != "worker_loss"
                            or observed["repaired_tp_ranks"] != [0, 1]
                            or observed["first_reply_tokens"] != 155
                            or observed["actor_loss_matches"] != 1):
                        raise RuntimeError("GRPO apply omission replay differs from the archived summary")
                if name == "coordinator_grpo_native":
                    native_recovery = report["coordinator_grpo_recovery"]
                    measured = tuple(native_recovery[key] for key in (
                        "generated_tokens_while_held", "delivered_tokens_while_held", "first_reply_policy",
                        "first_reply_tokens", "first_reply_actor_loss_matches", "rollout_logprobs_checked",
                    ))
                    if (measured != (0, 0, 1, 161, 1, False)
                            or report["source_sha256"]["receipt"] != _sha256(native_path)
                            or report["last_verified_stage"] != "worker_loss"):
                        raise RuntimeError("native coordinator GRPO summary disagrees with the measured case")
                if name == "resume_late_fault":
                    loss = report["late_recovery"]["stages"]["worker_loss"]
                    if (loss["denominator_status"] != "verified"
                            or loss["repeated_ids"] != ["old-a", "old-b"]
                            or loss["matched_final_queue_ids"] != ["old-a", "old-b"]):
                        raise RuntimeError("late fault must preserve the loss and denominator verdicts")
                if name == "resume_grpo_loss_cohort":
                    expected = {"cohort_rows": 4, "active_loss_tokens": 128,
                                "arms": {"healthy": {"status": "verified", "readbacks": {"observed": 4, "total": 4}},
                                         "old_weight": {"status": "failed_check", "readbacks": {"observed": 4, "total": 4}},
                                         "missing_readback": {"status": "missing_evidence", "readbacks": {"observed": 3, "total": 4}}}}
                    actual = report["grpo_loss_cohort"]
                    if (report["adapter"] != "grpo_loss_cohort" or
                            any(actual.get(key) != value for key, value in expected.items())):
                        raise RuntimeError("loss cohort summary disagrees with the archived receipt")
                if name in ("resume_grpo", "resume_ppo"):
                    tokens = {"actor": 6744} if case == "grpo" else {"actor": 3909, "critic": 3909}
                    update = report["resumed_update"]
                    if (update["algorithm"], update["checkpoint_step"], update["step"],
                            update["trajectories"], update["active_tokens"],
                            report["last_verified_stage"]) != (case, 50, 51, 32, tokens, "commit"):
                        raise RuntimeError(f"{name}: resumed step or consumed token evidence disagrees")
                elif name in ("resume_dp2_grpo", "resume_dp2_ppo"):
                    ranks = A800_DP2_COUNTS[case]
                    totals = {role: sum(counts.values()) for role, counts in ranks.items()}
                    update = report["resumed_update"]
                    if (update["algorithm"], update["checkpoint_step"], update["step"], update["trajectories"],
                            update["active_tokens"], update["rank_active_tokens"], report["last_verified_stage"]
                            ) != (case, 50, 51, 32, totals, ranks, "commit"):
                        raise RuntimeError(f"{name}: resumed step or rank token evidence disagrees")
                elif name == "resume_dp2_duplicate":
                    if report["next_action"]["detail"] != "Duplicate worker sample ID observed at resumed actor rank 1.":
                        raise RuntimeError(f"{name}: did not identify the worker rank consuming a duplicate")
                elif name == "resume_grpo_launcher":
                    launcher = report["grpo_launcher"]
                    if (report["adapter"], report["last_verified_stage"],
                            launcher["actual_loss_rows"], launcher["actual_mask_tokens"],
                            launcher["sample_changed_on_update"]) != ("grpo_launcher", "next_request", 4, 128, True):
                        raise RuntimeError(f"{name}: unexpected launcher loss or publication evidence")
                    if launcher["loss_request_readbacks"] != {"observed": 1, "total": 4}:
                        raise RuntimeError(f"{name}: unexpected weight readback coverage")
                elif name.startswith("ascend_optimizer_gate_"):
                    _verify_ascend_optimizer_gate_report(case, report)
                elif name.startswith("qwen_tp2_hccl_"):
                    _verify_qwen_tp2_hccl_report(case, report)
                elif name.startswith("qwen_hccl_"):
                    expected_request = {"check_status": expected_status, "observed_boundary": (
                        {"stage": "requests", "kind": "missing_evidence"} if case == "missing" else None
                    )}
                    if (report["observed_ranks"] != [TP0]
                            or report["rank_results"][TP0]["check_status"] != "worker_observed"
                            or report["engine_requests"] != expected_request):
                        raise RuntimeError(f"{name}: unexpected HCCL rank and engine verdicts")
                elif arguments[0] == "vllm-weight-update-group":
                    _verify_group_report(case, result, report)
                elif arguments[0] == "derived-state":
                    if case == "foreign":
                        if report is not None or "foreign update" not in result.stderr:
                            raise RuntimeError("KDA foreign evidence was not rejected on update identity")
                    elif report is None or report["reason"] != case:
                        raise RuntimeError(f"{name}: unexpected derived-state diagnosis")
                    if name in live_expected and report["target"] != live_expected[name]:
                        raise RuntimeError(f"{name}: incorrect rank or component in diagnostic output")
                elif arguments[0] == "request-adapter":
                    observed = report["observations"]
                    if case.startswith("reload_"):
                        binding = report["adapter_binding"]
                        expected_version = {"reload_healthy": "A", "reload_repaired": "B"}.get(case)
                        if (observed["worker_prefill_adapter_ids"] != [8]
                                or observed["request_artifact_sha256"] != binding["artifact_sha256"]
                                or report.get("verified_adapter_version") != expected_version
                                or ("worker_weights_sha256" in observed) != (case != "reload_missing")
                                or (case != "reload_missing" and
                                    (observed["worker_weights_sha256"] == binding["weights_sha256"])
                                    != (case != "reload_stale"))):
                            raise RuntimeError(f"{name}: unexpected reload binding or worker weights")
                    elif (observed.get("registered_adapter_ids") != [8]
                            or ("worker_prefill_adapter_ids" in observed) != (case != "missing")
                            or (case != "missing"
                                and observed["worker_prefill_adapter_ids"] != ([None] if case == "fault" else [8]))):
                        raise RuntimeError(f"{name}: unexpected request adapter observations")
                elif arguments[0] == "request-adapter-stream":
                    serial_versions = {
                        "fixed-a": ["A"] * 5,
                        "stale-a": ["A"] * 5,
                        "repaired-b": ["A", "A", "B", "B", "B"],
                        "evict-reload-b": ["A", "A", "B", "B", "B"],
                        "partial": ["A", "A", None, None, None],
                    }
                    first, versions = (live_expected[name] if name in live_expected else
                                       (2 if case in ("stale-a", "partial") else None, serial_versions[case]))
                    if (report["first_unverified_token"] != first
                            or [token["observed_version"] for token in report["token_results"]] != versions):
                        raise RuntimeError(f"{name}: unexpected first invalid token or adapter sequence")
                elif arguments[0] == "bf16-reload" and report is not None and (
                    report.get("evidence_mode"), report.get("score_check_scope")
                ) != (
                    "archived_receipt", "fixed_token_presence_and_finiteness",
                ):
                    raise RuntimeError(f"{name}: archived evidence scope was not recorded")
        summary["status"] = "passed"
    except Exception as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        (out / "validation-summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    print(json.dumps({"status": summary["status"], "wheel_sha256": actual_digest,
                      "out": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
