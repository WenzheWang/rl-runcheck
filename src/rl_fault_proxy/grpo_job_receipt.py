"""Save one native two-node A800 GRPO receipt and settle it after Slurm exits."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from . import grpo_restart_capture as capture
from . import grpo_worker_restart as restart
from .allocation_cost import _device_count, _elapsed_seconds
from .contracts import ContractError, canonical_hash, load_json_with_sha256, parse_json


_NATIVE_COORDINATES = {"job_id", "host", "ns"}
_NATIVE_REQUEST = _NATIVE_COORDINATES | {"step", "replica", "request", "pid"}
_NATIVE_ACTOR = _NATIVE_COORDINATES | {"actor_step", "publication_id"}
_NATIVE_FIELDS = {
    "normal_entry": _NATIVE_REQUEST,
    "normal_reply": _NATIVE_REQUEST | {"trajectory", "tokens", "policy"},
    "unscoped_entry": _NATIVE_REQUEST,
    "actual_policy_loss": _NATIVE_ACTOR | {"rank", "world", "finite", "rows"},
    "loss_inputs_unavailable": _NATIVE_ACTOR,
}
_NATIVE_INTS = {"ns", "step", "replica", "pid", "tokens", "policy", "actor_step", "rank", "world"}


def _native_event_well_formed(event):
    kind = event.get("event")
    if not isinstance(kind, str):
        return False
    fields = _NATIVE_FIELDS.get(kind, set())
    if not fields <= event.keys():
        return False
    scalar_types = {"rows": list, "finite": bool}
    if any(type(event[key]) is not (int if key in _NATIVE_INTS else scalar_types.get(key, str))
           for key in fields):
        return False
    if kind != "actual_policy_loss":
        return True
    return all(isinstance(row, dict) and isinstance(row.get("trajectory"), str)
               and type(row.get("tokens")) is int for row in event["rows"])


def _scoped_directory(run, job):
    if not job.isascii() or not job.isdecimal() or run.name != f"job-{job}" or run.is_symlink() or not run.is_dir():
        raise ContractError("expected the owned job-JOB_ID directory for this parent")
    return run / restart.JOB_RECEIPT


def _native_events(root, issues=None):
    for path in sorted(root.glob("coordinator-native-*.jsonl")):
        if path.is_symlink() or not path.is_file():
            raise ContractError(f"{path.name}: expected a regular native event file")
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                if issues is not None and not line.endswith(b"\n"):
                    issues.append({"file": path.name, "line": number, "kind": "truncated_tail"})
                    continue
                try:
                    event = parse_json(line, f"{path.name}:{number}")
                except ContractError:
                    if issues is None:
                        raise
                    issues.append({"file": path.name, "line": number, "kind": "invalid_line"})
                    continue
                if issues is not None and not _native_event_well_formed(event):
                    issues.append({"file": path.name, "line": number, "kind": "invalid_line"})
                    continue
                yield event


def _collect_arm(root, job, gates, actor_step=None, issues=None):
    entries = {replica: [] for replica in restart.REPLICAS}
    replies, reply_times, actor_events = [], [], []
    next_entry = {}
    stamped = set()
    for event in _native_events(root, issues):
        kind = event.get("event")
        if kind in ("normal_entry", "normal_reply", "unscoped_entry", "actual_policy_loss", "loss_inputs_unavailable"):
            if event.get("job_id", job) != job:
                raise ContractError("native event belongs to another Slurm parent")
            stamped.add("job_id" in event)
        if kind in ("normal_entry", "normal_reply") and event.get("step") == 0:
            replica = event["replica"]
            if type(replica) is not int or replica not in restart.REPLICAS:
                raise ContractError("native first-batch event has an unknown replica")
            gate = gates[replica]
            if ((event["host"], event["pid"]) != (gate["host"], gate["server_pid"])
                    or event["ns"] < gate["released_ns"]):
                raise ContractError("native first-batch event is outside the released server scope")
            if kind == "normal_entry":
                entries[replica].append(event)
            else:
                replies.append({key: event[key] for key in ("replica", "request", "trajectory", "tokens", "policy")})
                reply_times.append(event["ns"])
        elif kind == "normal_entry" and event.get("step") == 1:
            replica = event["replica"]
            host, timestamp = event["host"], event["ns"]
            if type(replica) is not int or replica not in restart.REPLICAS or host != gates[replica]["host"]:
                raise ContractError("next-policy entry has a different rollout replica or host")
            next_entry[host] = min(timestamp, next_entry.get(host, timestamp))
        elif kind in ("actual_policy_loss", "loss_inputs_unavailable"):
            actor_events.append(event)
    if len(stamped) > 1:
        raise ContractError("native session mixes events with and without a Slurm parent identity")
    entry_times = {}
    for replica, events in entries.items():
        for event in events:
            key = (replica, event["request"])
            if key in entry_times:
                raise ContractError("native request has multiple entry records")
            entry_times[key] = event["ns"]
    last_reply = {}
    for reply, timestamp in zip(replies, reply_times, strict=True):
        entered = entry_times.get((reply["replica"], reply["request"]))
        if (entered is None and not issues) or (entered is not None and timestamp < entered):
            raise ContractError("native reply did not follow a matching request entry")
        host = gates[reply["replica"]]["host"]
        last_reply[host] = max(timestamp, last_reply.get(host, timestamp))
    delivered = Counter(restart._trajectory_key(row) for row in replies)
    if actor_step is None and any(next_entry.get(host, 0) <= timestamp for host, timestamp in last_reply.items()):
        raise ContractError("first-update loss window is missing a next-policy entry on a rollout host")
    loss = []
    for event in actor_events:
        host, timestamp = event["host"], event["ns"]
        if host not in last_reply and (not issues or host not in {gate["host"] for gate in gates}):
            raise ContractError("actor loss event was recorded on an unrecognized host")
        if actor_step is None:
            if not last_reply[host] <= timestamp < next_entry[host]:
                continue
        else:
            claimed_step = event.get("actor_step")
            if event.get("job_id") != job or type(claimed_step) is not int or claimed_step < 1:
                raise ContractError("actor loss event is missing explicit parent or update identity")
            if claimed_step != actor_step:
                continue
            if event.get("publication_id") != gates[0]["update_id"] or timestamp < last_reply.get(host, 0):
                raise ContractError("first actor loss disagrees with the released publication or reply order")
            if host in next_entry and timestamp >= next_entry[host]:
                raise ContractError("first actor loss was observed after the next policy entered")
        if event["event"] == "loss_inputs_unavailable":
            raise ContractError("native actor reported unavailable first-update loss inputs")
        rank = event["rank"]
        if type(rank) is not int or rank not in range(4) or event["world"] != 4 or event["finite"] is not True:
            raise ContractError("native loss must be finite and recorded on the four actor ranks")
        loss.extend({"trajectory": row["trajectory"], "tokens": row["tokens"], "rank": rank}
                    for row in event["rows"] if actor_step is not None or restart._trajectory_key(row) in delivered)
    consumed = Counter(restart._trajectory_key(row) for row in loss)
    first = []
    for replica, events in entries.items():
        if issues and not events:
            continue
        if not events:
            raise ContractError(f"replica {replica}: missing first request entry")
        entry = min(events, key=lambda row: row["ns"])
        matches = [row for row in replies if (row["replica"], row["request"]) == (replica, entry["request"])]
        if issues and len(matches) != 1:
            continue
        if len(matches) != 1:
            raise ContractError(f"replica {replica}: first request has no unique reply")
        reply = matches[0]
        first.append({"replica": replica, "policy": reply["policy"], "request": reply["request"],
                      "trajectory": reply["trajectory"], "first_tokens": reply["tokens"],
                      "loss_matches": consumed[restart._trajectory_key(reply)]})
    return {
        "job_id": job, "gates": gates,
        "first_requests": first, "first_batch_replies": replies, "first_batch_loss_rows": loss,
        "first_policy_batch": {
            "reply_count": len(replies), "unique_request_ids": len({row["request"] for row in replies}),
            "distinct_trajectories": len({row["trajectory"] for row in replies}),
            "matched_exactly_once": sum(count == consumed[key] == 1 for key, count in delivered.items()),
        },
    }


def _new_receipt(job, arm=None):
    return {"schema": restart.JOB_SCHEMA, "job_id": job, "arm": arm, "accounting": None}


def collect(run, job, *, actor_step=None, unsealed=False):
    if actor_step is not None and (type(actor_step) is not int or actor_step != 1):
        raise ContractError("only the synchronous first actor step can be captured explicitly")
    if unsealed and actor_step is None:
        raise ContractError("an unsealed loss snapshot requires an explicit actor step")
    path = _scoped_directory(run, job)
    root = run / "update-capture"
    report = capture.inspect(run, job, 0)
    if report["check_status"] != "worker_observed":
        raise ContractError("both native replica releases must be verified before collecting actual loss")
    gates = [load_json_with_sha256(root / f"restart-release-{replica}.json")[0] for replica in restart.REPLICAS]
    if canonical_hash(gates) != report["grpo_restart_capture"]["native_release_sha256"]:
        raise ContractError("release receipts changed while collecting actual loss")
    existing = None
    if path.exists() or path.is_symlink():
        existing = _read_receipt(path, job)
        if existing.get("first_actor_step") == 1 and (actor_step is None or unsealed):
            if canonical_hash(existing["arm"]["gates"]) != canonical_hash(gates):
                raise ContractError("saved first actor step belongs to a different publication")
            if actor_step is None or not existing.get("first_loss_unsealed"):
                return path
    issues = [] if unsealed else None
    arm = _collect_arm(root, job, gates, actor_step, issues)
    receipt = _new_receipt(job, arm)
    if actor_step is not None:
        receipt["first_actor_step"] = actor_step
    if unsealed:
        receipt["first_loss_unsealed"] = True
    if issues:
        receipt["native_event_issues"] = issues
    if existing is not None:
        if existing["arm"] is None:
            return _save(path, {**receipt, "accounting": existing["accounting"]})
        if (existing["arm"] != arm or existing.get("first_actor_step") != actor_step
                or existing.get("first_loss_unsealed", False) != unsealed
                or existing.get("native_event_issues", []) != (issues or [])):
            raise ContractError("this job already has a different loss receipt")
        return path
    return _save(path, receipt)


def _read_receipt(path, job):
    if path.is_symlink() or not path.is_file():
        raise ContractError("expected a regular GRPO job receipt")
    receipt, _ = load_json_with_sha256(path)
    restart.job_receipt_header(receipt, job)
    return receipt


def _sacct_rows(sacct, job):
    rows = []
    for line in sacct.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        component, state, code, elapsed, tres = (field.strip() for field in line.split("|"))
        if component not in {f"{job}+0", f"{job}+1"}:
            raise ContractError("Slurm export contains a foreign parent or a non-allocation row")
        rows.append({"job_id": component, "state": state.split(" ", 1)[0].rstrip("+"),
                     "exit_code": code or None, "elapsed_seconds": _elapsed_seconds({"ElapsedRaw": elapsed}),
                     "gpu_count": _device_count(tres, "gres/gpu")})
    return sorted(rows, key=lambda row: row["job_id"])


def settle(run, job, sacct):
    path = _scoped_directory(run, job)
    if path.exists() or path.is_symlink():
        receipt = _read_receipt(path, job)
    else:
        known = (capture.inspect(run, job, 0) if capture.layout_present(run)
                 else capture.launcher_before_publication(run, job, 0))
        if known is None or known.get("scope_conflict") or (known.get("observed_boundary") or {}).get("stage") == "scope_conflict":
            raise ContractError("cannot associate the scheduler rows with this launcher directory")
        receipt = _new_receipt(job)
    accounting = {"rows": _sacct_rows(sacct, job)}
    bill = restart.parent_bill(accounting, job)
    old_bill = restart.parent_bill(receipt["accounting"], job)
    if old_bill["status"] == "verified":
        if bill["status"] == "verified" and accounting != receipt["accounting"]:
            raise ContractError("the current Slurm export disagrees with the settled allocation")
        return path
    return _save(path, {**receipt, "accounting": accounting})


def _save(path, receipt):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(receipt, stream, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--job-id", required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--sacct", type=Path, help="settle the receipt with an archived parent allocation export")
    action.add_argument("--first-actor-step", type=int, choices=(1,),
                        help="capture update-bound loss rows even when the next policy was never released")
    args = parser.parse_args()
    try:
        path = (settle(args.job_dir, args.job_id, args.sacct) if args.sacct else
                collect(args.job_dir, args.job_id, actor_step=args.first_actor_step,
                        unsealed=args.first_actor_step is not None))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"GRPO capture receipt: {exc}", file=sys.stderr)
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
