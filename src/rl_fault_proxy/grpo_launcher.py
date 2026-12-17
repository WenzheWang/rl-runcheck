"""Recompute one synchronous TP1 GRPO recovery from saved launcher evidence."""

from collections import Counter
from contextlib import contextmanager
from math import isfinite
import re

from .contracts import ContractError, nonempty, object_keys


SCHEMA = "resume-update-launcher/v1"
SAMPLED_PARAMETER = "model.layers.0.self_attn.o_proj.weight"


class MissingEvidence(Exception):
    pass


class ReplayBoundary(Exception):
    def __init__(self, stage, kind, detail):
        super().__init__(detail)
        self.stage, self.kind, self.detail = stage, kind, detail


@contextmanager
def verify(stages, name):
    try:
        yield
    except (MissingEvidence, KeyError) as exc:
        raise ReplayBoundary(name, "missing_evidence", f"Collect {exc}.") from exc
    except (ValueError, TypeError, IndexError) as exc:
        raise ReplayBoundary(name, "failed_check", str(exc)) from exc
    stages[name] = {"status": "verified"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_events(receipt, phase):
    rows = receipt[phase]
    require(isinstance(rows, list), f"{phase} events must be a list")
    candidates = set()
    for row in rows:
        require(isinstance(row, dict), f"{phase} event must be an object")
        require(row["run_id"] == receipt["run_id"] and row["phase"] == phase,
                f"{phase} event belongs to a different run or phase")
        require(type(row["pid"]) is int and row["pid"] > 0 and type(row["time_ns"]) is int
                and row["time_ns"] >= 0,
                f"{phase} event lacks a valid process or ordering field")
        candidates.add(row["candidate_id"])
    require(candidates <= {"grpo-qwen3-bf16-tp1"}, "Unexpected GRPO candidate")
    return sorted(rows, key=lambda row: row["time_ns"])


def take(events, name, **fields):
    return [row for row in events if row["event"] == name
            and all(row.get(key) == value for key, value in fields.items())]


def one(events, name, **fields):
    found = take(events, name, **fields)
    if not found:
        raise MissingEvidence(f"the {name} event for {fields}")
    require(len(found) == 1, f"{name} {fields}: expected one event, got {len(found)}")
    return found[0]


def between(events, opening, closing):
    return [row for row in events if opening["time_ns"] < row["time_ns"] < closing["time_ns"]]


def healthy_pair(row):
    control, targeted = (row["arms"][name] for name in ("control", "targeted"))
    caps = row["planned_tokens"]
    require(caps == [160, 96], "The paired request controls used different token caps")
    require(control["delivered_tokens"] == caps, "The control did not complete both requests")
    for arm in (control, targeted):
        delivered = arm["delivered_tokens"]
        require(isinstance(delivered, list) and len(delivered) == 2
                and all(type(count) is int and count >= 0 for count in delivered),
                "Each request arm must record two delivered token counts")
        ids = arm["request_sha256"]
        require(isinstance(ids, list) and len(ids) == 2
                and all(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) for value in ids),
                "Each request arm must record two scheduler IDs")
        before = arm["before_tokens"]
        require(isinstance(before, list) and len(before) == len(caps)
                and all(type(count) is int and 0 < count < cap
                        for count, cap in zip(before, caps, strict=True)),
                "Both requests must be generating at the intervention boundary")
    require(targeted["delivered_tokens"][1] == caps[1], "The neighbor did not complete after target abort")
    require(len(set(control["request_sha256"] + targeted["request_sha256"])) == 4,
            "The control and targeted requests did not have distinct scheduler IDs")
    terminal = targeted["target_scheduler_terminal"]
    require(terminal["request_sha256"] == targeted["request_sha256"][0], "Scheduler ID differs from target")
    require(terminal["run_id"] == row["run_id"], "Scheduler terminal belongs to a different run")
    require(terminal["status"] == "FINISHED_ABORTED" and terminal["still_active"] is False,
            "Abort did not terminate")
    delivered = targeted["delivered_tokens"][0]
    generated = terminal["output_tokens"]
    require(type(delivered) is int and type(generated) is int
            and targeted["before_tokens"][0] <= delivered <= generated < caps[0],
            "The target delivery conflicts with the scheduler's abort token count")
    require(row["first_after_resume"] == {"request_id": "first-resumed", "tokens": 4, "logprobs": 4},
            "The engine did not return the fixed recovery probe with all logprobs")
    return generated, delivered, targeted["delivered_tokens"][1]


def publication(events, update, after):
    ends = ("rollout_publish_start", "rollout_publish_returned")
    ids = {row["publication_id"] for event in ends for row in take(events, event, update=update)}
    if not ids:
        raise MissingEvidence(f"the publisher start and return at update {update}")
    require(len(ids) == 1, "Publisher receipts lack a common publication ID")
    publish_id = next(iter(ids))
    def endpoint(event):
        if take(events, event, update=update):
            return one(events, event, update=update)
        return one(events, event, publication_id=publish_id)

    opening, closing = (endpoint(event) for event in ends)
    require(all(row["owner"] == "ServerAdapter" and row["update"] == update for row in (opening, closing)),
            "Publisher start and return disagree on owner or update")
    require(after["time_ns"] < opening["time_ns"] < closing["time_ns"],
            "Publication start and return violate launcher order")
    active = between(events, opening, closing)
    require(opening["pid"] == closing["pid"], "Publisher receipts belong to different processes")
    require(isinstance(publish_id, str) and re.fullmatch("[0-9a-f]{32}", publish_id), "Invalid publication ID")
    earlier = set()
    for row in events:
        if row["time_ns"] >= opening["time_ns"]:
            break
        if row.get("owner") != "ServerAdapter":
            continue
        if row["event"] == "rollout_publish_start":
            earlier.add(row.get("publication_id"))
        elif row["event"] == "rollout_publish_returned":
            earlier.discard(row.get("publication_id"))
    require(not earlier and len(take(active, "rollout_publish_start", owner="ServerAdapter")) == 0, "Publisher had an overlapping update")
    def publication_event(event):
        # The identity match exposes misplaced receipts. The window also exposes
        # receipts whose update or publication ID disagrees with the sender.
        candidates = [row for row in take(events, event)
                      if row in active or (row.get("publication_id") == publish_id and row.get("update") == update)]
        if not candidates:
            raise MissingEvidence(f"the {event} receipt at update {update}")
        require(len(candidates) == 1, f"Expected one {event} receipt at update {update}")
        evidence = candidates[0]
        require(evidence["publication_id"] == publish_id and evidence["update"] == update,
                f"{event} belongs to a different publication or update")
        return evidence

    actual = publication_event("receiver_apply_returned")
    expected = publication_event("publisher_expected")
    require(opening["time_ns"] < expected["time_ns"] < actual["time_ns"] < closing["time_ns"],
            "Publisher expectation and receiver application violate publication order")
    sample = expected["sample"]
    require(expected["pid"] == opening["pid"], "Expected weight belongs to a different publisher")
    require(isinstance(sample, dict) and sample.get("name") == SAMPLED_PARAMETER
            and sample.get("dtype") == "torch.bfloat16"
            and isinstance(sample.get("shape"), list) and len(sample["shape"]) == 2
            and all(type(size) is int and size > 0 for size in sample["shape"])
            and isinstance(sample.get("sha256"), str) and re.fullmatch("[0-9a-f]{64}", sample["sha256"]),
            "Publisher did not observe the selected BF16 parameter")
    require(actual["owner"] == "vLLMColocateWorkerExtension"
            and type(actual["rank"]) is int and actual["rank"] == 0,
            "The application was not recorded by the TP1 rank 0 worker")
    require(actual["sample"] == sample, "Worker's applied parameter differs from publisher expectation")
    shared_memory = opening["use_shm"]
    require(type(shared_memory) is bool and shared_memory is closing["use_shm"] is actual["use_shm"],
            f"The sender and receiver transport receipts disagree at update {update}")
    return opening, closing, "shared_memory" if shared_memory else "device_ipc", {
        "publication_id": publish_id, "update": update, "sample": sample, "worker_pid": actual["pid"],
    }


def request_readback(admission, publication):
    snapshots = admission.get("worker_snapshots")
    if snapshots is None or snapshots == []:
        raise MissingEvidence("the request's TP1 worker snapshot")
    require(isinstance(snapshots, list) and len(snapshots) == 1
            and isinstance(snapshots[0], dict) and type(snapshots[0]["rank"]) is int
            and snapshots[0]["rank"] == 0, "Request lacks the TP1 rank 0 readback")
    require(snapshots[0]["worker_pid"] == publication["worker_pid"],
            "Request read back a different worker process")
    applied = {key: publication[key] for key in ("publication_id", "update", "sample")}
    require(snapshots[0]["applied"] == applied,
            "Request read back a different publication or update")
    require(snapshots[0]["active"] == publication["sample"],
            "Request's active parameter differs from publisher expectation")


def require_no_intervening_publication(events, closing, reply):
    concurrent = between(events, closing, reply)
    require(not take(concurrent, "rollout_publish_start", owner="ServerAdapter")
            and not take(concurrent, "receiver_apply_returned", owner="vLLMColocateWorkerExtension"),
            "A weight publication intervened before a request returned")


def request_reply(events, admission, policy, server_pid):
    reply = one(events, "native_generate_returned", request=admission["request"])
    require(admission["pid"] == reply["pid"] == server_pid,
            "Request and reply belong to different server processes")
    require(admission["time_ns"] < reply["time_ns"], "The normal reply preceded its admission")
    require(admission["policy_step"] == reply["admitted_step"] == reply["policy_step"] == policy,
            "Request or reply used an unexpected policy")
    require(type(reply["tokens"]) is int and reply["tokens"] > 0
            and type(reply["logprobs"]) is int and reply["logprobs"] == reply["tokens"],
            "Reply does not have one score per token")
    return reply


def request_trajectories(row):
    requests = row["request_sha256"]
    trajectories = row["trajectory_sha256"]
    require(isinstance(requests, list) and isinstance(trajectories, list) and requests
            and len(requests) == len(trajectories)
            and all(isinstance(value, str) and value for value in requests + trajectories),
            "Missing exact request-to-trajectory evidence at the loss boundary")
    return list(zip(requests, trajectories, strict=True))


def _replay(receipt, summary):
    stages = summary["stages"]
    with verify(stages, "checkpoint"):
        require(type(receipt["exit_code"]) is int and receipt["exit_code"] == 0,
                "The archived launcher did not exit successfully")
        seed = load_events(receipt, "seed")
        resumed = load_events(receipt, "resume")
        checkpoint = receipt["checkpoint"]
        files = checkpoint["sealed"]
        require(isinstance(files, list) and files, "Empty checkpoint seal")
        names = []
        for name, digest in files:
            require(isinstance(name, str) and name and isinstance(digest, str)
                    and re.fullmatch("[0-9a-f]{64}", digest), "Invalid checkpoint manifest entry")
            names.append(name)
        require(len(set(names)) == len(names) and names == checkpoint["rechecked"],
                "The checkpoint readback differs from the sealed file list")
        require({"model_world_size_1_rank_0.pt", "optim_world_size_1_rank_0.pt",
                 "extra_state_world_size_1_rank_0.pt", "data.pt"} <= set(names),
                "The checkpoint seal lacks the expected rank-0 state")
        seed_done = one(seed, "trainer_actor_returned")
        restored = one(resumed, "trainer_load_returned")
        require(seed_done["update"] == restored["update"] == 1
                and seed_done["time_ns"] < restored["time_ns"], "Restore does not follow the sealed seed step")
        require(restored["resume_mode"] == "resume_path"
                and restored["path"] == "/work/seed/checkpoints/global_step_1", "Unexpected restore checkpoint path")
        summary["checkpoint_step"] = restored["update"]

    with verify(stages, "restored_publication"):
        restored_open, restored_close, transport, restored_publication = publication(resumed, 1, restored)
        summary.update(restored_policy_transport=transport, restored_publication=restored_publication)

    with verify(stages, "targeted_abort"):
        probe_start = one(resumed, "controlled_pair_start")
        pair = one(resumed, "controlled_pair_complete")
        generated, delivered, neighbor = healthy_pair(pair)
        require(probe_start["policy_step"] == pair["policy_step"] == 1 and probe_start["pid"] == pair["pid"]
                and restored_close["time_ns"] < probe_start["time_ns"] < pair["time_ns"],
                "Invalid paired-request server or probe window")
        summary.update(target_scheduler_tokens=generated, target_delivered_tokens=delivered,
                       neighbor_delivered_tokens=neighbor)

    with verify(stages, "first_request"):
        admissions = take(resumed, "native_generate_admitted")
        if not admissions:
            raise MissingEvidence("the first normal request after the abort probe")
        first = admissions[0]
        require(pair["time_ns"] < first["time_ns"] and first["policy_step"] == 1, "Invalid first normal admission")
        request_readback(first, restored_publication)
        first_reply = request_reply(resumed, first, 1, pair["pid"])
        require_no_intervening_publication(resumed, restored_close, first_reply)
        summary["first_request_tokens"] = first_reply["tokens"]

    with verify(stages, "worker_loss"):
        dispatch = one(resumed, "trainer_actor_dispatch", update=2)
        returned = one(resumed, "trainer_actor_returned", update=2)
        require(restored["pid"] == dispatch["pid"] == returned["pid"]
                and first_reply["time_ns"] < dispatch["time_ns"] < returned["time_ns"],
                "Update did not follow the normal rollout in the restored trainer")
        losses = take(between(resumed, dispatch, returned), "worker_policy_loss")
        if not losses:
            raise MissingEvidence("the actual worker loss")
        require(all(type(row["value"]) in (float, int) and isfinite(row["value"]) for row in losses),
                "Nonfinite or malformed policy loss scalar")
        dispatched = Counter(request_trajectories(dispatch))
        consumed = Counter(value for row in losses for value in request_trajectories(row))
        require(consumed <= dispatched, "Actual loss used different trajectories from the dispatch")
        if consumed != dispatched:
            raise MissingEvidence("the remaining worker loss observations for the dispatched trajectories")
        require(len({request for request, _ in consumed}) == sum(consumed.values()), "A rollout request was consumed twice")
        observed = between(admissions, pair, dispatch)
        require(all(loss["pid"] == restored_open["pid"] for loss in losses),
                "Actual loss came from a different actor worker")
        missing = {request for request, _ in consumed} - {item["request"] for item in observed}
        if len(observed) < sum(consumed.values()) and missing:
            raise MissingEvidence("all admissions used by the actual loss")
        token_counts = {}
        readback_count = 0
        last_reply = first_reply
        for admission in observed:
            reply = request_reply(resumed, admission, 1, pair["pid"])
            key = (admission["request"], reply["trajectory_sha256"])
            require(reply["time_ns"] < dispatch["time_ns"] and consumed[key] == 1,
                    "Actual loss did not use the matching policy-1 reply")
            # The archived launcher read back the first request at each policy.
            # Validate later readbacks if present and report the actual coverage.
            snapshots = admission.get("worker_snapshots")
            if snapshots is not None and snapshots != []:
                request_readback(admission, restored_publication)
                readback_count += 1
            if reply["time_ns"] > last_reply["time_ns"]:
                last_reply = reply
            token_counts[key] = reply["tokens"]
        require_no_intervening_publication(resumed, restored_close, last_reply)
        require(len(observed) == sum(consumed.values()), "Actual loss used an unobserved request")
        require(all(type(row["active_tokens"]) is int and row["active_tokens"] > 0 for row in losses)
                and type(dispatch["active_tokens"]) is int, "Invalid active token counts")
        active = sum(row["active_tokens"] for row in losses)
        require(active == dispatch["active_tokens"], "Actual loss mask token count differs from dispatch")
        require(all(row["active_tokens"] == sum(token_counts[key] for key in request_trajectories(row))
                    for row in losses), "Actual loss mask count differs from the matching rollout tokens")
        summary.update(actual_loss_rows=sum(consumed.values()), actual_mask_tokens=active,
                       actual_loss_values=[row["value"] for row in losses],
                       loss_request_readbacks={"observed": readback_count, "total": len(token_counts)})

    with verify(stages, "updated_publication"):
        opened, closing, transport, updated_publication = publication(resumed, 2, returned)
        require(updated_publication["publication_id"] != restored_publication["publication_id"],
                "The updated publication reused the restored publication ID")
        require(opened["pid"] == restored_open["pid"]
                and updated_publication["worker_pid"] == restored_publication["worker_pid"],
                "The updated publication moved to a different actor or rollout worker")
        previous = restored_publication["sample"]
        current = updated_publication["sample"]
        require(all(previous[key] == current[key] for key in ("name", "dtype", "shape")),
                "The updated publication did not sample the same parameter")
        summary.update(updated_policy_transport=transport, updated_publication=updated_publication,
                       sample_changed_on_update=previous["sha256"] != current["sha256"])
        require(summary["sample_changed_on_update"], "The sampled weights did not change in this run")

    with verify(stages, "next_request"):
        following = next((admission for admission in admissions if admission["time_ns"] > returned["time_ns"]), None)
        if following is None:
            raise MissingEvidence("a normal admission after the observed update")
        require(closing["time_ns"] < following["time_ns"], "A request was admitted before publication completed")
        request_readback(following, updated_publication)
        reply = request_reply(resumed, following, 2, pair["pid"])
        require_no_intervening_publication(resumed, closing, reply)
        summary["next_request_tokens"] = reply["tokens"]


def audit(receipt):
    """Return (stage, kind, detail, summary) for one recorded recovery."""
    object_keys(receipt, {"schema", "run_id"}, {"checkpoint", "seed", "resume", "exit_code"}, "receipt")
    if receipt["schema"] != SCHEMA:
        raise ContractError(f"receipt.schema: expected {SCHEMA}")
    nonempty(receipt["run_id"], "receipt.run_id")
    summary = {"stages": {}}
    try:
        _replay(receipt, summary)
    except ReplayBoundary as exc:
        summary["stages"][exc.stage] = {"status": exc.kind, "reason": exc.detail}
        return exc.stage, exc.kind, exc.detail, summary
    return None, None, "The observed recovery and sampled weight publications are consistent.", summary
