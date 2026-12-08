"""Recompute single-node verl observer-v1 lifecycle receipts from source records."""

from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from .allocation_cost import allocation_cost
from .contracts import ContractError, nonempty, number, object_keys, parse_json


def _index(value, where, minimum=1):
    if type(value) is not int or value < minimum:
        raise ContractError(f"{where}: expected integer >= {minimum}")
    return value


def _record_file(root, relative, sources):
    path = root / relative
    raw = path.read_bytes()
    sources[relative.as_posix()] = sha256(raw).hexdigest()
    return raw


def _jsonl(raw, name):
    for index, line in enumerate(raw.splitlines(), 1):
        yield parse_json(line, f"{name}:{index}")


def _finite(row, key, where):
    value = row.get(key)
    number(value, f"{where}.{key}", nonnegative=True)
    return value


def _read_segment(root, name, sources):
    def read(relative):
        return _record_file(root, Path(name) / relative, sources)

    clock = parse_json(read("run-clock.json"), f"{name}/run-clock.json")
    exit_record = parse_json(read("exit.json"), f"{name}/exit.json")
    job = clock.get("job_id")
    if not isinstance(job, str) or not job.isdecimal() or exit_record.get("job_id") != job:
        raise ContractError(f"{name}: run clock and exit must identify the same parent job")
    origin = _index(clock.get("origin_epoch_ns"), f"{name}.origin_epoch_ns")
    exit_code = _index(exit_record.get("exit_code"), f"{name}.exit_code", 0)
    events = []
    heads = set()
    traces = sorted((root / name / "events").glob("rl_obs_*.jsonl"))
    for path in traces:
        for row in _jsonl(read(Path("events") / path.name), f"{name}/{path.name}"):
            event = row.get("event")
            head = row.get("source_head")
            pid = _index(row.get("pid"), f"{name}.pid")
            nonempty(head, f"{name}.source_head")
            if (row.get("observer_schema") != 1 or not isinstance(event, dict)
                    or path.name != f"rl_obs_{pid}.jsonl"):
                raise ContractError(f"{name}: unsupported or mismatched observer row")
            heads.add(head)
            if event.get("kind") == "observer_origin" and event.get("origin_ns") != origin:
                raise ContractError(f"{name}: observer and segment clock origins differ")
            events.append(event)
    if len(heads) != 1 or not any(event.get("kind") == "observer_origin" for event in events):
        raise ContractError(f"{name}: expected an observer trace with one source revision and a clock anchor")
    metrics = {}
    for row in _jsonl(read("metrics.jsonl"), f"{name}/metrics.jsonl"):
        scalars = row.get("data")
        if not isinstance(scalars, dict):
            raise ContractError(f"{name}: metrics data must be an object")
        if "timing_s/step" not in scalars:
            continue
        step = _index(row.get("step"), f"{name}.step")
        if step in metrics or scalars.get("training/global_step") != step:
            raise ContractError(f"{name}: duplicate or mismatched training metric step {step}")
        metrics[step] = scalars
    return job, origin, next(iter(heads)), exit_code == 0 and exit_record.get("phase") == "complete", events, metrics


def _windows(events, metrics, where):
    spans = []
    for event in events:
        if event.get("kind") != "span" or event.get("status") != "success":
            continue
        start = _finite(event, "start_s", where)
        end = _finite(event, "end_s", where)
        if end <= start or not isinstance(event.get("name"), str):
            raise ContractError(f"{where}: invalid successful span")
        spans.append((start, end, event["name"]))
    windows = sorted((start, end) for start, end, name in spans if name == "step")
    if len(windows) != len(metrics) or any(
        earlier[1] > later[0] for earlier, later in zip(windows, windows[1:])
    ):
        raise ContractError(f"{where}: successful step spans do not match metrics")
    starts = [start for start, _ in windows]
    steps = sorted(metrics)

    def assign(start, end):
        index = bisect_right(starts, start) - 1
        if index < 0 or windows[index][1] < end:
            return None
        return steps[index]

    return spans, dict(zip(steps, windows)), assign


def _audit_segment(events, metrics, where, algorithm, reference, group_size):
    spans, windows, assign = _windows(events, metrics, where)
    phases = defaultdict(dict)
    roles = ("update_actor", "update_critic") if algorithm == "ppo" else ("update_actor",)
    order = ["gen", *(["ref"] if reference else []), *(["values"] if algorithm == "ppo" else []),
             "adv", *reversed(roles), "update_weights"]
    required = set(order)
    for start, end, name in spans:
        step = assign(start, end)
        if step is not None and name in required:
            if name in phases[step]:
                raise ContractError(f"{where}: step {step} repeats phase {name}")
            phases[step][name] = (start, end)

    commits = {}
    calls = Counter()
    generations = {}
    consumptions = defaultdict(list)
    for event in events:
        kind = event.get("kind")
        if kind == "observation_error":
            raise ContractError(f"{where}: observer reported an error")
        if kind == "optimizer_step":
            time = _finite(event, "at_s", where)
            step = assign(time, time)
            matched = [role for role in roles if role in phases[step]
                       and phases[step][role][0] <= time <= phases[step][role][1]]
            if len(matched) != 1:
                raise ContractError(f"{where}: optimizer call is outside a unique actor/critic update")
            calls[step, matched[0]] += 1
        elif kind == "actor_update_return":
            time = _finite(event, "commit_s", where)
            step = _index(event.get("global_step"), f"{where}.global_step")
            if step in commits or assign(time, time) != step:
                raise ContractError(f"{where}: duplicate or unbound actor return")
            commits[step] = time
        elif kind == "generation_ready":
            sample = event.get("sample_id")
            nonempty(sample, f"{where}.sample_id")
            if sample in generations:
                raise ContractError(f"{where}: duplicate ready sample {sample}")
            generations[sample] = event
        elif kind == "committed_usage":
            if type(event.get("is_padding")) is not bool:
                raise ContractError(f"{where}: committed sample needs an explicit padding flag")
            if event["is_padding"]:
                continue
            step = _index(event.get("global_step"), f"{where}.global_step")
            if step not in metrics:
                raise ContractError(f"{where}: sample committed to an unobserved update")
            consumptions[step].append(event)

    results = []
    consumed = set()
    for step, scalars in sorted(metrics.items()):
        if required - phases[step].keys() or step not in commits:
            raise ContractError(f"{where}: step {step} missing required phase or actor return")
        for before, after in zip(order, order[1:]):
            if phases[step][before][1] > phases[step][after][0]:
                raise ContractError(f"{where}: step {step} phase {before} does not precede {after}")
        actor_start, actor_end = phases[step]["update_actor"]
        if not actor_start <= commits[step] <= actor_end <= phases[step]["update_weights"][0]:
            raise ContractError(f"{where}: step {step} actor return and publication are out of order")
        gradient_norms = {}
        for role in roles:
            if not calls[step, role]:
                raise ContractError(f"{where}: step {step} missing {role} optimizer call")
            metric = "actor/grad_norm" if role == "update_actor" else "critic/grad_norm"
            gradient_norms[metric] = _finite(scalars, metric, where)
        reward = scalars.get("critic/rewards/mean")
        number(reward, f"{where}.reward")
        groups = Counter()
        tokens = 0
        versions = set()
        for sample in consumptions[step]:
            sample_id = sample.get("sample_id")
            nonempty(sample_id, f"{where}.sample_id")
            group = sample.get("group_id")
            nonempty(group, f"{where}.group_id")
            ready = generations.get(sample_id)
            keys = ("group_id", "response_len", "min_policy_version", "max_policy_version")
            if (ready is None or sample_id in consumed or any(sample.get(key) != ready.get(key) for key in keys)
                    or sample.get("commit_s") != commits[step] or _finite(ready, "ready_s", where) > commits[step]):
                raise ContractError(f"{where}: step {step} unmatched or repeated consumed sample {sample_id}")
            length = _index(sample.get("response_len"), f"{where}.response_len")
            lo = _index(sample.get("min_policy_version"), f"{where}.min_policy_version", 0)
            hi = _index(sample.get("max_policy_version"), f"{where}.max_policy_version", lo)
            versions.add((lo, hi))
            active = _index(sample.get("active_tokens"), f"{where}.active_tokens", 0)
            ranges = sample.get("active_ranges")
            if not isinstance(ranges, list):
                raise ContractError(f"{where}: sample lacks response mask ranges")
            previous_end = counted = 0
            for bounds in ranges:
                if not isinstance(bounds, list) or len(bounds) != 2 or any(type(x) is not int for x in bounds):
                    raise ContractError(f"{where}: malformed response mask range")
                left, right = bounds
                if not previous_end <= left < right <= length:
                    raise ContractError(f"{where}: overlapping or invalid response mask range")
                previous_end = right
                counted += right - left
            if counted != active:
                raise ContractError(f"{where}: active token count disagrees with response mask")
            consumed.add(sample_id)
            groups[group] += 1
            tokens += active
        if not groups or set(groups.values()) != {group_size} or tokens == 0:
            raise ContractError(f"{where}: step {step} has incomplete groups or no active tokens")
        results.append({
            "step": step,
            "actor_optimizer_calls": calls[step, "update_actor"],
            "critic_optimizer_calls": calls[step, "update_critic"],
            "trajectories": sum(groups.values()),
            "groups": len(groups),
            "active_response_tokens": tokens,
            "reward_mean": reward,
            "gradient_norms": gradient_norms,
            "consumed_policy_version_ranges": sorted(versions),
            "step_seconds": windows[step][1] - windows[step][0],
            "logged_step_seconds": _finite(scalars, "timing_s/step", where),
        })
    return results, consumed


def replay(root: Path, spec: dict) -> dict:
    """Join original observer traces, metric rows and Slurm parent allocations."""
    object_keys(spec, {"schema_version", "algorithm", "expected_steps", "group_size",
                       "reference", "segments", "parent_jobs"}, set(), "lifecycle spec")
    algorithm = spec["algorithm"]
    if spec["schema_version"] != 1 or algorithm not in ("grpo", "ppo") or type(spec["reference"]) is not bool:
        raise ContractError("unsupported lifecycle schema, algorithm or reference declaration")
    expected = _index(spec["expected_steps"], "expected_steps")
    group_size = _index(spec["group_size"], "group_size")
    names = spec["segments"]
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name or Path(name).name != name or name == ".." for name in names)
            or len(set(names)) != len(names)):
        raise ContractError("segments must be unique direct subdirectories")
    sources = {}
    raw = _record_file(root, Path("sacct.psv"), sources)
    cost = allocation_cost(raw, spec["parent_jobs"])
    jobs = {job["job_id"]: job for job in cost["jobs"]}
    consumed = set()
    results = []
    heads = set()
    origins = set()
    terminal = True
    for name in names:
        job, origin, head, exited, events, metrics = _read_segment(root, name, sources)
        if job not in jobs or origin in origins:
            raise ContractError(f"{name}: job missing from ledger or duplicate segment clock")
        origins.add(origin)
        heads.add(head)
        rows, samples = _audit_segment(events, metrics, name, algorithm, spec["reference"], group_size)
        if consumed & samples:
            raise ContractError(f"{name}: consumed trajectory reused across segments")
        consumed.update(samples)
        results.extend(rows)
        terminal &= exited and jobs[job]["state"] == "COMPLETED"
    if len(heads) != 1 or [row["step"] for row in results] != list(range(1, len(results) + 1)):
        raise ContractError("segments disagree on observer revision or update steps have gaps/overlaps")
    if len(results) > expected:
        raise ContractError("observed updates exceed the frozen expected step count")
    status = "complete" if terminal and cost["summary"]["complete"] and len(results) == expected else "incomplete"
    return {
        "schema_version": 1, "status": status, "algorithm": algorithm, "reference": spec["reference"],
        "expected_steps": expected, "verified_steps": len(results), "observer_head": next(iter(heads)),
        "scope": "observer-v1 single-node update and allocation replay; precision and native worker buffers are separate evidence",
        "totals": {key: sum(row[key] for row in results) for key in (
            "actor_optimizer_calls", "critic_optimizer_calls", "trajectories", "groups", "active_response_tokens")},
        "steps": results, "allocations": cost, "source_sha256": sources,
    }
