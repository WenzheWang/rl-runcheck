"""Audit a fixed, three-arm native GRPO loss cohort from saved receipts."""

from copy import deepcopy
import re

from . import grpo_launcher as launcher
from .contracts import ContractError, nonempty, object_keys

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
