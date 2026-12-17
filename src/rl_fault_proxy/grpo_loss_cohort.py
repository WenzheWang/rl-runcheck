"""Audit a fixed, three-arm native GRPO loss cohort from saved receipts."""

from copy import deepcopy
import math
import re

from . import grpo_launcher as launcher
from .contracts import ContractError, nonempty, number, object_keys

SCHEMA = "resume-update-loss-cohort/v1"
ARMS = ("healthy", "old_weight", "missing_readback")
HEX = re.compile(r"[0-9a-f]{64}\Z")


class Boundary(Exception):
    def __init__(self, stage, kind, detail):
        self.stage, self.kind, self.detail = stage, kind, detail


def check(ok, stage, detail):
    if not ok:
        raise Boundary(stage, "failed_check", detail)


def need(ok, stage, detail):
    if not ok:
        raise Boundary(stage, "missing_evidence", detail)


def event(rows, name, stage):
    found = [r for r in rows if r.get("event") == name]
    need(found, stage, f"Collect {name} event.")
    return found


def snapshot(value, publication, stage):
    check(isinstance(value, dict) and value.get("rank") == 0
          and value.get("worker_pid") == publication["worker_pid"], stage,
          "Readback worker identity differs from publisher")
    check(value.get("applied") == {k: publication[k] for k in ("publication_id", "update", "sample")},
          stage, "Readback applied publication differs")
    active = value.get("active")
    sample = publication["sample"]
    check(isinstance(active, dict) and all(active.get(k) == sample[k] for k in ("name", "dtype", "shape"))
          and isinstance(active.get("sha256"), str) and HEX.fullmatch(active["sha256"]),
          stage, "Readback active sample has invalid metadata")
    return active


def _audit(receipt, summary):
    stages = summary["stages"]
    object_keys(receipt, {"schema", "run_id", "arms"}, set(), "cohort receipt")
    check(receipt["schema"] == SCHEMA, "cohort_inputs", "Unexpected cohort schema")
    nonempty(receipt["run_id"], "cohort.run_id")
    arms = receipt["arms"]
    check(isinstance(arms, dict) and set(arms) == set(ARMS), "cohort_inputs", "Expected exactly three arms")
    attempts = []
    seals = []
    rows_by_arm = {}
    for arm in ARMS:
        wrapper = arms[arm]
        check(isinstance(wrapper, dict) and set(wrapper) == {"attempt_id", "receipt"},
              "cohort_inputs", f"Invalid {arm} wrapper")
        attempt = wrapper["attempt_id"]
        check(isinstance(attempt, str) and bool(attempt) and bool(HEX.fullmatch(attempt)),
              "cohort_inputs", f"Invalid {arm} pseudonym attempt ID")
        attempts.append(attempt)
        native = wrapper["receipt"]
        check(isinstance(native, dict) and native.get("run_id") == receipt["run_id"],
              "cohort_inputs", f"{arm} belongs to another seed run")
        seals.append(native.get("checkpoint"))
        rows = native.get("resume")
        check(isinstance(rows, list) and all(isinstance(r, dict) for r in rows),
              "cohort_inputs", f"Invalid {arm} events")
        rows_by_arm[arm] = rows
    check(len(set(attempts)) == 3, "cohort_inputs", "Attempt IDs are not distinct")
    check(all(seal == seals[0] for seal in seals), "cohort_inputs", "Checkpoint seals differ")
    baseline = None
    baseline_order = None
    prepared = {}
    for arm in ARMS:
        rows = rows_by_arm[arm]
        native = arms[arm]["receipt"]
        admissions = [r for r in event(rows, "native_generate_admitted", "cohort_inputs")
                      if r.get("policy_step") == 1]
        check(len(admissions) == 4, "cohort_inputs", f"{arm} needs four policy-1 admissions")
        admissions.sort(key=lambda r: r["time_ns"])
        slots = {}
        fingerprint = {}
        for admission in admissions:
            request = admission.get("request")
            slot = (admission.get("prompt_sha256"), admission.get("prompt_replica"))
            check(isinstance(slot[0], str) and HEX.fullmatch(slot[0])
                  and type(slot[1]) is int and slot[1] in (0, 1)
                  and type(admission.get("sampling_seed")) is int,
                  "cohort_inputs", "Invalid prompt identity or sampling seed")
            check(slot not in slots and isinstance(request, str) and HEX.fullmatch(request),
                  "cohort_inputs", "Duplicate slot or invalid request")
            slots[slot] = admission
            fingerprint[slot] = admission["sampling_seed"]
        check(len({slot[0] for slot in slots}) == 2
              and all({(prompt, replica) for replica in (0, 1)} <= set(slots)
                      for prompt in {slot[0] for slot in slots}),
              "cohort_inputs", "Expected two logical prompts with two replicas each")
        dispatch = [r for r in event(rows, "trainer_actor_dispatch", "cohort_inputs")
                    if r.get("update") == 2]
        check(len(dispatch) == 1 and dispatch[0].get("active_tokens") == 128,
              "cohort_inputs", "Update-2 active mask differs")
        replies = {r.get("request"): r for r in event(rows, "native_generate_returned", "cohort_inputs")
                   if r.get("policy_step") == 1}
        loss = [r for r in event(rows, "worker_policy_loss", "cohort_inputs")
                if r["time_ns"] > dispatch[0]["time_ns"] and r.get("policy_step", 1) == 1]
        # Loss events occur after dispatch and before its update-2 return.
        returned = [r for r in event(rows, "trainer_actor_returned", "cohort_inputs")
                    if r.get("update") == 2]
        check(len(returned) == 1, "cohort_inputs", "Missing unique update-2 return")
        loss = [r for r in loss if r["time_ns"] < returned[0]["time_ns"]]
        linked = {}
        for row in loss:
            requests, trajectories, inputs = (row.get(k) for k in
                                               ("request_sha256", "trajectory_sha256", "loss_input_sha256"))
            need(inputs is not None, "cohort_inputs", "Collect loss_input_sha256.")
            check(all(isinstance(x, list) for x in (requests, trajectories, inputs))
                  and len(requests) == len(trajectories) == len(inputs),
                  "cohort_inputs", "Loss arrays differ in length")
            for request, trajectory, digest in zip(requests, trajectories, inputs, strict=True):
                check(request in {a["request"] for a in admissions} and request in replies
                      and replies[request].get("trajectory_sha256") == trajectory
                      and isinstance(digest, str) and HEX.fullmatch(digest),
                      "cohort_inputs", "Loss input lacks matching request and reply")
                slot = next(s for s, a in slots.items() if a["request"] == request)
                check(slot not in linked, "cohort_inputs", "Loss consumed a slot twice")
                linked[slot] = (trajectory, digest)
        check(set(linked) == set(slots) and sum(r.get("active_tokens", 0) for r in loss) == 128,
              "cohort_inputs", "Loss does not cover four slots and 128 active tokens")
        signature = (fingerprint, linked)
        if baseline is None:
            baseline = signature
        else:
            check(signature == baseline, "cohort_inputs", "Cross-arm prompt, seed, trajectory or loss input differs")
        order = [(next(slot for slot, adm in slots.items() if adm["request"] == a["request"]),
                  a["sampling_seed"]) for a in admissions]
        if baseline_order is None:
            baseline_order = order
        else:
            check(order == baseline_order, "cohort_inputs", "Submit slot identities differ across arms")
        prepared[arm] = (rows, native, admissions, replies)
    stages["cohort_inputs"] = {"status": "verified"}

    for arm in ARMS:
        rows, native, admissions, replies = prepared[arm]
        releases = event(rows, "native_cohort_released", "release_gate")
        check(not [r for r in rows if r.get("event") == "controlled_old_readback"] or arm == "old_weight",
              "release_gate", "Unexpected controlled readback arm")
        check(len(releases) == 4, "release_gate", "Expected exactly four releases")
        release_by_request = {}
        for release in releases:
            request = release.get("request")
            check(release.get("run_id") == native["run_id"] and release.get("phase") == "resume"
                  and type(release.get("pid")) is int and type(release.get("time_ns")) is int
                  and request in {a["request"] for a in admissions}
                  and release.get("policy_step") == 1 and request not in release_by_request,
                  "release_gate", "Invalid or duplicate release")
            admission = next(a for a in admissions if a["request"] == request)
            check(release["pid"] == admission["pid"]
                  and release.get("candidate_id") == admission.get("candidate_id")
                  and max(a["time_ns"] for a in admissions) < release["time_ns"] < replies[request]["time_ns"],
                  "release_gate", "Release must follow admission and precede reply")
            release_by_request[request] = release
        positions = [release_by_request[a["request"]].get("submit_position") for a in admissions]
        check(positions == [0, 1, 2, 3], "release_gate", "Release submit positions differ")
        chronological = sorted(releases, key=lambda r: r["time_ns"])
        check([r["submit_position"] for r in chronological] == [0, 1, 2, 3],
              "release_gate", "Release chronology differs from submit order")
        if arm == "old_weight":
            controlled = event(rows, "controlled_old_readback", "release_gate")
            check(len(controlled) == 1, "release_gate", "Expected one controlled readback")
            old = controlled[0]
            target = admissions[1]
            check(old.get("request") == target["request"] and old.get("policy_step") == 1
                  and old.get("run_id") == native["run_id"] and old.get("phase") == "resume"
                  and old.get("pid") == target["pid"]
                  and old.get("candidate_id") == target.get("candidate_id")
                  and admissions[0]["time_ns"] < old["time_ns"] < target["time_ns"]
                  < release_by_request[target["request"]]["time_ns"],
                  "release_gate", "Controlled readback is not before second slot release")
            pub = launcher.audit(native)[3].get("restored_publication")
            healthy_pub = launcher.audit(arms["healthy"]["receipt"])[3].get("restored_publication")
            need(pub is not None and healthy_pub is not None, "release_gate",
                 "Collect restored publisher evidence.")
            check(pub["sample"] == healthy_pub["sample"], "release_gate",
                  "Restored publisher samples differ across arms")
            before = old.get("before")
            observed = old.get("observed")
            restored = old.get("restored")
            need(all(x is not None for x in (before, observed, restored)),
                 "release_gate", "Collect controlled before, observed and restored snapshots.")
            before_active = snapshot(before, pub, "release_gate")
            observed_active = snapshot(observed, pub, "release_gate")
            snapshot(restored, pub, "release_gate")
            source = old.get("old_source")
            check(isinstance(source, dict) and source == observed_active
                  and source != before_active, "release_gate", "Old source is not the observed older sample")
            check(before_active == pub["sample"] and before == restored and observed_active != before_active
                  and target.get("worker_snapshots") == [observed],
                  "release_gate", "Controlled old readback or restoration differs")
        stages[f"{arm}_release_gate"] = {"status": "verified"}
    stages["release_gate"] = {"status": "verified"}

    outcomes = {}
    for arm in ARMS:
        native = arms[arm]["receipt"]
        stage, kind, _, result = launcher.audit(native)
        coverage = result.get("loss_request_readbacks")
        if arm == "old_weight":
            check((stage, kind) == ("worker_loss", "failed_check"), "arm_audit", "Old arm did not fail worker loss")
            repaired = deepcopy(native)
            admission = next(r for r in repaired["resume"] if r.get("event") == "native_generate_admitted"
                             and r.get("policy_step") == 1 and r.get("request") == next(
                                 x["request"] for x in rows_by_arm[arm] if x.get("event") == "controlled_old_readback"))
            old = next(x for x in rows_by_arm[arm] if x.get("event") == "controlled_old_readback")
            admission["worker_snapshots"][0]["active"] = deepcopy(old["restored"]["active"])
            repaired_stage, repaired_kind, _, repaired_result = launcher.audit(repaired)
            check((repaired_stage, repaired_kind) == (None, None)
                  and repaired_result.get("loss_request_readbacks") == {"observed": 4, "total": 4},
                  "arm_audit", "Repaired old arm lacks complete 4/4 replay")
            coverage = repaired_result["loss_request_readbacks"]
        elif arm == "missing_readback":
            cohort_admissions = sorted((r for r in rows_by_arm[arm] if r.get("event") == "native_generate_admitted"
                                        and r.get("policy_step") == 1), key=lambda r: r["time_ns"])
            check([bool(r.get("worker_snapshots")) for r in cohort_admissions] == [True, False, True, True],
                  "arm_audit", "Missing readback must occupy second submit slot")
            check((stage, kind) == (None, None) and coverage == {"observed": 3, "total": 4},
                  "arm_audit", "Missing arm raw replay or readback count differs")
            kind = "missing_evidence"
        else:
            check((stage, kind) == (None, None) and coverage == {"observed": 4, "total": 4},
                  "arm_audit", "Healthy arm replay or readback count differs")
            kind = "verified"
        outcomes[arm] = {"status": kind, "readbacks": coverage}
    stages["arm_audit"] = {"status": "verified"}
    summary.update(cohort_rows=4, active_loss_tokens=128, arms=outcomes)


def audit(receipt):
    """Return (stage, kind, detail, summary) using the launcher adapter protocol."""
    summary = {"stages": {}}
    try:
        _audit(receipt, summary)
    except Boundary as exc:
        summary["stages"][exc.stage] = {"status": exc.kind, "reason": exc.detail}
        return exc.stage, exc.kind, exc.detail, summary
    return None, None, "The fixed loss cohort replay is consistent.", summary


TP2_GATE_SCHEMA = "ascend-grpo-tp2-admission/v1"
TP2_GATE_STAGES = {
    "healthy": (("healthy_allow", set(), set(), True),),
    "faulty": (
        ("rank1_skipped", {"1"}, set(), False),
        ("rank1_readback_missing", set(), {"1"}, False),
        ("repaired_allow", set(), set(), True),
    ),
}


def _tp2_require(condition, detail):
    if not condition:
        raise ContractError(detail)


def _tp2_digest(value):
    return isinstance(value, str) and bool(HEX.fullmatch(value))


def _check_tp2_stages(arm, stages, expected):
    ranks = {"0", "1"}
    requirements = TP2_GATE_STAGES[arm]
    _tp2_require(isinstance(stages, list) and len(stages) == len(requirements),
                 f"{arm}: admission evidence is incomplete")
    publications = []
    for observed, (name, stale, missing, admitted) in zip(stages, requirements, strict=True):
        fields = {"name", "publication", "readbacks", "admitted", "engine_requests",
                  "generated_tokens", "delivered_tokens"}
        object_keys(observed, fields, set(), name)
        _tp2_require(observed["name"] == name, f"{arm}: incorrect gate sequence")
        publication = observed["publication"]
        _tp2_require(_tp2_digest(publication), f"{name}: missing publication identity")
        publications.append(publication)
        readbacks = observed["readbacks"]
        _tp2_require(isinstance(readbacks, dict) and set(readbacks) == ranks - missing,
                     f"{name}: incorrect rank readback coverage")
        _tp2_require(all(_tp2_digest(value) for value in readbacks.values()),
                     f"{name}: invalid shard digest")
        _tp2_require({rank for rank, digest in readbacks.items() if digest != expected[rank]} == stale,
                     f"{name}: incorrect active shard")
        _tp2_require(observed["admitted"] is admitted, f"{name}: incorrect admission decision")
        _tp2_require(all(type(observed[key]) is int and observed[key] == 0
                        for key in ("engine_requests", "generated_tokens", "delivered_tokens")),
                     f"{name}: observed native generation or delivery before release")
    _tp2_require(len(set(publications)) == 1, f"{arm}: admission crosses publications")
    return publications[0]


def _check_tp2_cohort(arm, row, restored_update):
    inputs = row["cohort"]
    _tp2_require(isinstance(inputs, list) and len(inputs) == 4, f"{arm}: expected four actual loss inputs")
    hashes = {"trajectory_sha256", "logprob_sha256", "loss_input_sha256"}
    total = 0
    for slot, sample in enumerate(inputs):
        object_keys(sample, hashes | {"slot", "tokens"}, set(), f"{arm}.cohort[{slot}]")
        _tp2_require(type(sample["slot"]) is int and sample["slot"] == slot
                     and type(sample["tokens"]) is int and sample["tokens"] > 0
                     and all(_tp2_digest(sample[key]) for key in hashes),
                     f"{arm}: invalid actual loss input at slot {slot}")
        total += sample["tokens"]
    _tp2_require(row["actor_workers"] == 2 and row["active_tokens"] == total,
                 f"{arm}: actual actor coverage differs from the cohort")
    _tp2_require(row["first_request_policy"] == restored_update
                 and row["first_request_logprobs"] == inputs[0]["tokens"],
                 f"{arm}: first request policy or logprob coverage differs")


def _check_tp2_capture(arm, row, publication):
    capture = row["capture"]
    fields = {"publisher_role", "publication", "publisher_processes", "receiver_processes", "publisher_events",
              "checkpoint", "restored_update", "parameter", "dtype", "shard_shape", "tp_axis", "tp_world_size"}
    object_keys(capture, fields, set(), f"{arm}.capture")
    _tp2_require(capture["publisher_role"] == "actor_exporter" and capture["publication"] == publication
                 and capture["checkpoint"] == row["checkpoint"], f"{arm}: foreign publisher or checkpoint")
    producers = capture["publisher_processes"]
    source_events = capture["publisher_events"]
    workers = capture["receiver_processes"]
    object_keys(workers, {"0", "1"}, set(), f"{arm}.capture.receiver_processes")
    _tp2_require(isinstance(producers, list) and producers and isinstance(source_events, list)
                 and len(source_events) == len(producers)
                 and all(_tp2_digest(value) for value in [*producers, *source_events, *workers.values()]),
                 f"{arm}: missing source event or process identity")
    _tp2_require(len(set(producers)) == len(producers) and len(set(source_events)) == len(source_events)
                 and len(set(workers.values())) == 2 and not set(producers).intersection(workers.values()),
                 f"{arm}: publisher and native worker observations are not distinct")
    shape = capture["shard_shape"]
    _tp2_require(capture["parameter"] == "model.layers.0.self_attn.o_proj.weight"
                 and capture["dtype"] == "torch.bfloat16" and capture["tp_axis"] == 1
                 and capture["tp_world_size"] == 2 and isinstance(shape, list) and len(shape) == 2
                 and all(type(size) is int and size > 0 for size in shape), f"{arm}: unexpected BF16 TP2 layout")
    update = capture["restored_update"]
    _tp2_require(type(update) is int and update == 1, f"{arm}: expected the captured step-1 restore")
    return update


def audit_tp2_gate(receipt):
    """Check the saved native TP2 experiment without importing the NPU runtime."""
    object_keys(receipt, {"schema", "arms", "gate_boundary", "counter_source"}, set(), "TP2 gate receipt")
    _tp2_require(receipt["schema"] == TP2_GATE_SCHEMA, "Unexpected TP2 admission schema")
    _tp2_require(receipt["gate_boundary"] == "caller_before_vllm_generate_admitted"
                 and receipt["counter_source"] == "native_generation_entry_and_caller_response",
                 "Unexpected native generation boundary")
    arms = receipt["arms"]
    object_keys(arms, set(TP2_GATE_STAGES), set(), "TP2 arms")
    publications = set()
    required = {"checkpoint", "data", "expected", "capture", "stages", "cohort", "active_tokens", "actor_workers",
                "first_request_policy", "first_request_logprobs", "timing_ms"}
    for arm, row in arms.items():
        object_keys(row, required, set(), arm)
        expected = row["expected"]
        object_keys(expected, {"0", "1"}, set(), f"{arm}.expected")
        _tp2_require(all(_tp2_digest(key) for key in (row["checkpoint"], row["data"], *expected.values()))
                     and expected["0"] != expected["1"], f"{arm}: missing independent TP2 bindings")
        publication = _check_tp2_stages(arm, row["stages"], expected)
        publications.add(publication)
        _check_tp2_cohort(arm, row, _check_tp2_capture(arm, row, publication))
        timing = row["timing_ms"]
        components = {"gate_wall_ms", "positive_readback_ms", "positive_lookup_ms", "positive_decision_ms"}
        object_keys(timing, components | {"repair_ms"}, set(), f"{arm}.timing_ms")
        for field in components:
            number(timing[field], f"{arm}.timing_ms.{field}", nonnegative=True)
        if arm == "faulty":
            number(timing["repair_ms"], f"{arm}.timing_ms.repair_ms", nonnegative=True)
        else:
            _tp2_require(timing["repair_ms"] is None, "The healthy arm records an unexpected repair")
        recorded = sum(timing[key] for key in components - {"gate_wall_ms"}) + (timing["repair_ms"] or 0)
        _tp2_require(timing["gate_wall_ms"] + 0.001 >= recorded, f"{arm}: timing components exceed gate time")
    _tp2_require(len(publications) == 2, "The healthy and faulty attempts reuse a publication identity")
    healthy = arms["healthy"]
    for field in ("checkpoint", "data", "expected", "cohort", "active_tokens"):
        _tp2_require(healthy[field] == arms["faulty"][field], f"Paired TP2 arms disagree on {field}")
    return {"loss_rows": len(healthy["cohort"]), "active_tokens": healthy["active_tokens"],
            "first_request_policy": healthy["first_request_policy"]}


TP2_LATE_GATE_SCHEMA = "ascend-grpo-tp2-late/v1"


def _ordered_events(*events):
    return all(type(event) is int and event > 0 for event in events) and list(events) == sorted(set(events))


def _check_late_actor(actor, update, replies):
    object_keys(actor, {"update", "dispatch", "returned", "losses", "active_tokens"}, set(), "actor")
    _tp2_require(actor["update"] == update + 1 and all(
        _ordered_events(reply["reply"], actor["dispatch"], actor["returned"]) for reply in replies.values()
    ), "actor dispatch does not follow the current rollout cohort")
    _tp2_require(isinstance(actor["losses"], list) and len(actor["losses"]) == 4, "expected four loss rows")
    consumed = {}
    workers = set()
    active_tokens = 0
    for loss in actor["losses"]:
        object_keys(loss, {"worker", "event", "active_tokens", "consumed"}, set(), "loss")
        _tp2_require(isinstance(loss["consumed"], dict) and len(loss["consumed"]) == 1
                     and _ordered_events(actor["dispatch"], loss["event"], actor["returned"]),
                     "loss row is outside the actor update")
        request, trajectory = next(iter(loss["consumed"].items()))
        _tp2_require(request not in consumed and request in replies
                     and trajectory == replies[request]["trajectory"],
                     "actor did not consume each current trajectory exactly once")
        _tp2_require(type(loss["active_tokens"]) is int
                     and loss["active_tokens"] == replies[request]["delivered_tokens"],
                     "actor loss token count differs from the rollout row")
        consumed[request] = trajectory
        workers.add(loss["worker"])
        active_tokens += loss["active_tokens"]
    _tp2_require(consumed.keys() == replies.keys() and len(workers) == 2
                 and type(actor["active_tokens"]) is int and actor["active_tokens"] == active_tokens,
                 "actor loss coverage or denominator differs")


def _check_late_requests(row, update):
    replies = {}
    ready = row["ready"]
    object_keys(ready, {"event", "request"}, set(), "publication ready")
    _tp2_require(isinstance(row["replies"], list) and len(row["replies"]) == 4, "expected four native replies")
    for reply in row["replies"]:
        object_keys(reply, {"request", "submit", "enter", "reply", "policy", "publication",
                            "trajectory", "logprobs", "engine_requests", "generated_tokens",
                            "delivered_tokens"}, set(), "native reply")
        request = reply["request"]
        _tp2_require(isinstance(request, str) and request and request not in replies
                     and _ordered_events(ready["event"], reply["submit"], reply["enter"], reply["reply"]),
                     "native request duplicated or entered before release")
        _tp2_require(reply["publication"] == row["publication"] and reply["policy"] == update
                     and reply["engine_requests"] == 1
                     and all(type(reply[key]) is int and reply[key] == 32
                             for key in ("generated_tokens", "delivered_tokens", "logprobs"))
                     and isinstance(reply["trajectory"], str) and reply["trajectory"],
                     "native reply lacks current policy, token or logprob evidence")
        replies[request] = reply
    first = min(replies.values(), key=lambda item: item["submit"])
    first_entry = min(replies.values(), key=lambda item: item["enter"])
    _tp2_require(first["request"] == first_entry["request"] == ready["request"],
                 "original request did not resume first")
    _check_late_actor(row["actor"], update, replies)
    return first


def _check_late_gates(row, prior_rank_one, start):
    update = row["update"]
    loaded = row["loaded"]
    gates = row["gates"]
    _tp2_require(isinstance(gates, list) and len(gates) == (2 if prior_rank_one else 1),
                 "incorrect admission sequence")
    last = start
    for gate in gates:
        object_keys(gate, {"event", "request", "publication", "readbacks", "admitted", "foreign_ranks",
                           "engine_requests", "generated_tokens", "delivered_tokens"}, set(), "admission")
        _tp2_require(_ordered_events(last, gate["event"], row["ready"]["event"])
                     and gate["publication"] == row["publication"], "admission crosses event order or publication")
        _tp2_require(all(type(gate[key]) is int and gate[key] == 0
                         for key in ("engine_requests", "generated_tokens", "delivered_tokens")),
                     "observed engine entry, generation or delivery before release")
        _tp2_require(gate["request"] == row["ready"]["request"], "admission changed the original request")
        last = gate["event"]
    final = gates[-1]
    _tp2_require(final["admitted"] is True and final["foreign_ranks"] == [] and final["readbacks"] == loaded,
                 f"update {update}: release requires fresh readback from both ranks")
    if prior_rank_one:
        denied = gates[0]
        _tp2_require(denied["admitted"] is False and denied["foreign_ranks"] == [1]
                     and denied["readbacks"] == {"0": loaded["0"], "1": prior_rank_one},
                     "rejection must identify the actual prior-update rank 1 receipt")


def audit_tp2_late_gate(receipt):
    """Verify archived native TP2 admissions across the three captured GRPO updates."""
    object_keys(receipt, {"schema", "gate_boundary", "engine_entry_event", "updates"}, set(), "TP2 late receipt")
    _tp2_require(receipt["gate_boundary"] == "caller_before_vllm_generate_admitted"
                 and receipt["engine_entry_event"] == "tp2_engine_entered",
                 "unexpected native engine entry boundary")
    _tp2_require(receipt["schema"] == TP2_LATE_GATE_SCHEMA and isinstance(receipt["updates"], list)
                 and len(receipt["updates"]) == 3, "expected the archived three-update TP2 sequence")
    ranks = {"0", "1"}
    previous = None
    publications = set()
    results = []
    for update, row in enumerate(receipt["updates"], 1):
        object_keys(row, {"update", "publication", "publisher_returns", "expected_shards", "loaded",
                          "loaded_events", "gates", "ready", "replies", "actor", "gate_ms"}, set(), "update")
        publication = row["publication"]
        _tp2_require(row["update"] == update and isinstance(publication, str) and publication
                     and publication not in publications, "missing or repeated update publication")
        publications.add(publication)
        loaded = row["loaded"]
        expected = row["expected_shards"]
        loaded_events = row["loaded_events"]
        returns = row["publisher_returns"]
        for mapping in (loaded, expected, loaded_events):
            object_keys(mapping, ranks, set(), "TP2 rank map")
        workers = set()
        for rank in sorted(ranks):
            tracked = loaded[rank]
            object_keys(tracked, {"update", "publication", "worker", "shard"}, set(), "active shard")
            _tp2_require(tracked["update"] == update and tracked["publication"] == publication
                         and tracked["shard"] == expected[rank] and isinstance(tracked["worker"], str)
                         and tracked["worker"], "active shard differs from publisher expectation")
            workers.add(tracked["worker"])
        _tp2_require(isinstance(returns, dict) and len(returns) == len(workers) == 2
                     and not workers.intersection(returns)
                     and all(type(event) is int and event > 0 for event in (*returns.values(), *loaded_events.values())),
                     "missing independent publisher or worker event")
        start = max(*returns.values(), *loaded_events.values())
        if previous:
            _tp2_require(_ordered_events(previous["actor"]["returned"], min(loaded_events.values())),
                         "update is out of sequence")
        _check_late_gates(row, previous["loaded"]["1"] if update == 3 else None, start)
        first = _check_late_requests(row, update)
        _tp2_require(type(row["gate_ms"]) in (int, float) and 0 < row["gate_ms"] < math.inf,
                     "invalid measured gate duration")
        results.append({"update": update, "first_request": first["request"], "policy": first["policy"],
                        "pre_admission_generated_tokens": row["gates"][0]["generated_tokens"],
                        "pre_admission_delivered_tokens": row["gates"][0]["delivered_tokens"],
                        "rejected_ranks": row["gates"][0]["foreign_ranks"], "gate_ms": row["gate_ms"],
                        "first_request_logprobs": first["logprobs"], "loss_tokens": row["actor"]["active_tokens"]})
        previous = row
    return results
