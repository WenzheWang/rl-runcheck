"""Offline replay of synthetic examples or explicit archived summary packets."""

from importlib import resources
import re

from .contracts import ContractError, load_json, number, object_keys, parse_json


def _integer(value: object, where: str, expected: int) -> None:
    if type(value) is not int or value != expected:
        raise ContractError(f"{where}: expected {expected}")


def _nonnegative_integer(value: object, where: str) -> None:
    if type(value) is not int or value < 0:
        raise ContractError(f"{where}: expected nonnegative integer")


def _preflight(value: object, name: str) -> dict:
    where = f"preflight.{name}"
    object_keys(value, {"scope", "backend_requested", "backend_passed", "call_count",
                        "loader_sha256", "matches"}, set(), where)
    if value["scope"] != "constructor arguments only":
        raise ContractError(f"{where}.scope: unsupported provenance scope")
    if value["backend_requested"] != "sdpa":
        raise ContractError(f"{where}.backend_requested: frozen request changed")
    if not isinstance(value["backend_passed"], str) or not value["backend_passed"]:
        raise ContractError(f"{where}.backend_passed: expected backend name")
    _integer(value["call_count"], f"{where}.call_count", 1)
    if not isinstance(value["loader_sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", value["loader_sha256"]) is None:
        raise ContractError(f"{where}.loader_sha256: expected source digest")
    computed = value["backend_requested"] == value["backend_passed"]
    if type(value["matches"]) is not bool or value["matches"] != computed:
        raise ContractError(f"{where}.matches: disagrees with observed call")
    return {"requested": value["backend_requested"], "passed": value["backend_passed"],
            "call_count": value["call_count"], "matches": computed,
            "loader_sha256": value["loader_sha256"]}


def _step(value: object, index: int) -> dict:
    where = f"steps[{index}]"
    object_keys(value, {"step", "global_step", "values_s", "critic_update_s", "actor_update_s",
                        "critic_vf_loss", "critic_grad_norm", "actor_loss", "actor_grad_norm"}, set(), where)
    _integer(value["step"], f"{where}.step", index)
    _integer(value["global_step"], f"{where}.global_step", index)
    for key in ("values_s", "critic_update_s", "actor_update_s"):
        number(value[key], f"{where}.{key}", nonnegative=True)
        if value[key] <= 0:
            raise ContractError(f"{where}.{key}: expected positive phase time")
    for key in ("critic_grad_norm", "actor_grad_norm"):
        number(value[key], f"{where}.{key}", nonnegative=True)
    number(value["critic_vf_loss"], f"{where}.critic_vf_loss", nonnegative=True)
    number(value["actor_loss"], f"{where}.actor_loss")
    return value


def _attempt(value: object, name: str, state: str, exit_code: str,
             phase: str | None = None, receipt_exit: int | None = None) -> dict:
    where = f"attempts.{name}"
    required = {"state", "elapsed_s", "gpu_count", "accounting_exit"}
    if phase is not None:
        required.update(("phase", "receipt_exit"))
    object_keys(value, required, set(), where)
    if value["state"] != state or value["accounting_exit"] != exit_code:
        raise ContractError(f"{where}: accounting state or exit changed")
    _nonnegative_integer(value["elapsed_s"], f"{where}.elapsed_s")
    _integer(value["gpu_count"], f"{where}.gpu_count", 1)
    if phase is not None:
        if value["phase"] != phase:
            raise ContractError(f"{where}.phase: receipt phase changed")
        _integer(value["receipt_exit"], f"{where}.receipt_exit", receipt_exit)
    return value


def evaluate_packet(packet: dict) -> dict:
    """Validate the frozen receipts, then derive the replay report from observed fields."""
    object_keys(packet, {"schema_version", "case", "preflight", "steps", "attempts"}, {"origin"}, "packet")
    _integer(packet["schema_version"], "schema_version", 1)
    if packet["case"] != "critic-backend":
        raise ContractError("case: unsupported example")
    object_keys(packet["preflight"], {"baseline", "fixed"}, set(), "preflight")
    before = _preflight(packet["preflight"]["baseline"], "baseline")
    after = _preflight(packet["preflight"]["fixed"], "fixed")
    if before["matches"] or after["matches"] is not True or before["passed"] != "flash_attention_2":
        raise ContractError("preflight: expected observed override and corrected call")
    if before["loader_sha256"] == after["loader_sha256"]:
        raise ContractError("preflight: source digests must distinguish baseline and fix")
    if not isinstance(packet["steps"], list) or len(packet["steps"]) != 2:
        raise ContractError("steps: expected two archived PPO updates")
    steps = [_step(value, index) for index, value in enumerate(packet["steps"], 1)]
    object_keys(packet["attempts"], {"failed_training", "staging_failure", "successful_training"}, set(), "attempts")
    attempts = packet["attempts"]
    failed = _attempt(attempts["failed_training"], "failed_training", "FAILED", "1:0", "rl-training", 1)
    staging = _attempt(attempts["staging_failure"], "staging_failure", "FAILED", "127:0")
    succeeded = _attempt(attempts["successful_training"], "successful_training", "COMPLETED", "0:0", "complete", 0)
    gpu_seconds = {name: attempt["elapsed_s"] * attempt["gpu_count"] for name, attempt in
                   (("failed_training", failed), ("staging_failure", staging), ("successful_training", succeeded))}
    return _describe_origin(packet, {
        "case": "critic-backend", "mode": "archived_evidence_replay", "status": "archived_packet_consistent",
        "scope": "Caller-supplied two-step PPO receipt; constructor arguments and recorded metrics only",
        "observed_cause": "The value-head loader passed flash_attention_2 despite the frozen sdpa request.",
        "preflight": {"baseline": before, "fixed": after},
        "ppo_steps": steps,
        "attempts": {
            "failed_training": {"status": failed["state"], "gpu_seconds": gpu_seconds["failed_training"], "exit_code": failed["receipt_exit"]},
            "staging_failure": {"status": staging["state"], "gpu_seconds": gpu_seconds["staging_failure"],
                                "accounting_exit": staging["accounting_exit"]},
            "successful_training": {"status": succeeded["state"], "gpu_seconds": gpu_seconds["successful_training"],
                                    "exit_code": succeeded["receipt_exit"]}
        },
        "ppo_branch_allocated_gpu_seconds": sum(gpu_seconds.values()),
        "remediation": "Pass the configured sdpa backend to the value-head constructor; rerun the same preflight before device training.",
        "next_step": "Use a longer, separately validated run to assess value-estimation quality; two updates establish path execution only.",
        "sources": {
            "baseline_preflight": "archived constructor-argument receipt; requested, passed, call count, loader source SHA-256",
            "fixed_preflight": "archived corrected constructor-argument receipt; same fields",
            "ppo_metrics": "archived per-step global step, value-forward seconds, critic/actor update seconds, loss, and gradient norm",
            "training_exits": "archived failed and successful training phase and process exit codes",
            "slurm_accounting": "archived parent-attempt state, elapsed allocation seconds, one allocated GPU per attempt, and accounting exit code"
        },
        "limits": ["Checks the packaged summary; original logs and scheduler receipts are not authenticated by this command.",
                   "Replays archived sanitized receipts; performs no model execution or live environment check.",
                   "Constructor call evidence does not establish attention-kernel execution.",
                   "Two steps do not establish stable value quality or general performance."]
    })


def _describe_origin(packet, report):
    origin = packet.get("origin", "archive")
    if origin == "archive":
        return report
    if origin != "synthetic":
        raise ContractError("unsupported replay origin")
    report.update(
        mode="synthetic_replay", status="synthetic_packet_consistent",
        scope="Project-authored synthetic packet; example counts and times are illustrative.",
        limits=["Checks example arithmetic and decision rules. No hardware measurements."],
    )
    if "sources" in report:
        report["sources"] = {"fixture": "project-authored synthetic input"}
    return report


def replay_critic_backend(receipt=None) -> dict:
    if receipt is not None:
        return evaluate_packet(load_json(receipt))
    raw = resources.files("rl_fault_proxy").joinpath("data/critic_backend.json").read_bytes()
    return evaluate_packet(parse_json(raw, "bundled critic-backend evidence"))


def evaluate_surrogate_packet(packet: dict) -> dict:
    """Recompute fault coverage, reward signal and observed costs for one archived pilot."""
    object_keys(packet, {"schema_version", "case", "model", "revision", "source_summary_sha256",
                         "candidate_layers", "fault_iteration", "planned_updates", "allocation",
                         "trials"}, {"origin"}, "surrogate packet")
    _integer(packet["schema_version"], "schema_version", 1)
    synthetic = packet.get("origin") == "synthetic"
    model = "synthetic-transformer" if synthetic else "Qwen2.5-0.5B-Instruct"
    if packet["case"] != "small-to-large" or packet["model"] != model:
        raise ContractError("not the bundled surrogate case")
    for key, length in (("revision", 40), ("source_summary_sha256", 64)):
        if type(packet[key]) is not str or re.fullmatch(r"[0-9a-f]{%d}" % length, packet[key]) is None:
            raise ContractError(f"{key}: invalid digest")
    _integer(packet["fault_iteration"], "fault_iteration", 4)
    _integer(packet["planned_updates"], "planned_updates", 6)
    if packet["candidate_layers"] != list(range(0, 24, 3)):
        raise ContractError("candidate_layers: expected the archived eight-layer mapping")
    rows = packet["trials"]
    object_keys(rows, {f"{role}-{condition}" for role in ("reference", "candidate")
                       for condition in ("healthy", "injected")}, set(), "trials")
    sizes = {}
    for name, row in rows.items():
        object_keys(row, {"parameter_count", "peak_allocated_bytes", "wall_time_s", "updates",
                          "first_nonfinite_iteration", "checkpoint_reload_verified",
                          "distinct_rewards"}, set(), name)
        size = row["parameter_count"]
        _nonnegative_integer(size, f"{name}.parameter_count")
        role = name.split("-", 1)[0]
        if size == 0 or sizes.setdefault(role, size) != size:
            raise ContractError(f"{name}: expected consistent nonzero parameter count for the model role")
        if synthetic:
            _integer(size, f"{name}.parameter_count", 1000 if role == "reference" else 600)
        _nonnegative_integer(row["peak_allocated_bytes"], f"{name}.peak_allocated_bytes")
        number(row["wall_time_s"], f"{name}.wall_time_s", nonnegative=True)
        if row["peak_allocated_bytes"] == 0 or row["wall_time_s"] == 0:
            raise ContractError(f"{name}: expected positive observed memory and wall time")
        if row["checkpoint_reload_verified"] is not True or row["distinct_rewards"] != [0.1]:
            raise ContractError(f"{name}: unexpected reload or reward observation")
        if name.endswith("-injected"):
            _integer(row["first_nonfinite_iteration"], f"{name}.first_nonfinite_iteration", 4)
            _integer(row["updates"], f"{name}.updates", 3)
        else:
            if row["first_nonfinite_iteration"] is not None:
                raise ContractError(f"{name}: unexpected nonfinite gradient in control")
            _integer(row["updates"], f"{name}.updates", 6)
    if sizes["candidate"] >= sizes["reference"]:
        raise ContractError("candidate must have fewer parameters than the reference")
    allocation = packet["allocation"]
    object_keys(allocation, {"elapsed_s", "gpu_count"}, set(), "allocation")
    _integer(allocation["gpu_count"], "allocation.gpu_count", 1)
    _nonnegative_integer(allocation["elapsed_s"], "allocation.elapsed_s")
    if allocation["elapsed_s"] < sum(row["wall_time_s"] for row in rows.values()):
        raise ContractError("allocation duration cannot be shorter than its four serial trials")
    ratios = {}
    for condition in ("healthy", "injected"):
        reference, candidate = rows[f"reference-{condition}"], rows[f"candidate-{condition}"]
        ratios[condition] = {key: candidate[key] / reference[key] for key in
                             ("parameter_count", "peak_allocated_bytes", "wall_time_s")}
    return _describe_origin(packet, {
        **packet,
        "status": "archived_packet_consistent",
        "mode": "archived_evidence_replay",
        "retained_fault": {"kind": "injected_gradient_inf", "first_iteration": 4,
                           "optimizer_updates_before_rejection": 3},
        "candidate_to_reference": ratios,
        "gpu_seconds_for_four_trial_allocation": allocation["elapsed_s"] * allocation["gpu_count"],
        "next_action": "validate_reward_signal_before_selecting_proxy",
        "limits": ["Rewards were constant across all observed responses.",
                   "Coverage is limited to one injected gradient fault on a shared gradient path.",
                   "Full optimizer state, natural faults, distributed weight sync and target hardware remain unverified.",
                   "Run durations are single observations. The allocation covers these four trials.",
                   "Replay checks the packaged observations, not the original artifacts."],
    })


def replay_small_to_large(receipt=None) -> dict:
    if receipt is not None:
        return evaluate_surrogate_packet(load_json(receipt))
    raw = resources.files("rl_fault_proxy").joinpath("data/small_to_large.json").read_bytes()
    return evaluate_surrogate_packet(parse_json(raw, "bundled small-to-large evidence"))
