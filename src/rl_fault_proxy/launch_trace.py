"""Check a synchronous BF16-style launch canary recorded by the framework adapter.

An adapter reports hashes after putting both sides in the same logical representation.
Each invocation audits one run and one initial update. A positive verdict covers only
the recorded milestones. This code never submits or restarts a distributed job.
"""
import math
import re

from .contracts import ContractError, canonical_hash, nonempty, object_keys

STAGES = ("rank_ready", "base_loaded", "first_sync", "rollout", "score", "update", "publish", "resumed_rollout")
SHA = re.compile(r"[0-9a-f]{64}")


def _hash(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def audit_canary(spec, trace):
    object_keys(spec, {"run_id", "config_sha256", "base_policy", "next_policy", "ranks", "group_size",
                       "requires_reference", "requires_critic", "max_logprob_abs_delta"}, set(), "canary")
    for key in ("run_id", "base_policy", "next_policy"):
        nonempty(spec[key], key)
    if not _hash(spec["config_sha256"]) or spec["base_policy"] == spec["next_policy"]:
        raise ContractError("need effective configuration SHA256 and distinct policy versions")
    for key in ("ranks", "group_size"):
        if type(spec[key]) is not int or spec[key] < 1:
            raise ContractError(f"invalid {key}")
    if any(type(spec[key]) is not bool for key in ("requires_reference", "requires_critic")):
        raise ContractError("reference and critic flags must be boolean")
    if not _finite(spec["max_logprob_abs_delta"]) or spec["max_logprob_abs_delta"] < 0:
        raise ContractError("invalid frozen logprob threshold")
    object_keys(trace, {"run_id", "config_sha256", "events"}, set(), "trace")
    if (trace["run_id"], trace["config_sha256"]) != (spec["run_id"], spec["config_sha256"]):
        raise ContractError("trace belongs to a different run or effective configuration")
    events = trace["events"]
    if not isinstance(events, list) or len(events) > len(STAGES):
        raise ContractError("invalid length for a normalized startup trace")
    for index, event in enumerate(events):
        if not isinstance(event, dict) or event.get("stage") != STAGES[index]:
            raise ContractError("startup trace must be a chronological prefix of the expected canary")
    completed = []
    status, reason = "awaiting_evidence", "next milestone missing"
    old, new = spec["base_policy"], spec["next_policy"]
    for event in events:
        stage = event["stage"]
        if stage == "rank_ready":
            ranks = event.get("members")
            passed = (isinstance(ranks, list) and all(type(n) is int for n in ranks)
                      and sorted(ranks) == list(range(spec["ranks"])))
        elif stage == "base_loaded":
            passed = event.get("policy") == old and _hash(event.get("actor_digest"))
        elif stage in ("first_sync", "publish"):
            expected = events[1 if stage == "first_sync" else 5].get("actor_digest")
            passed = (_hash(expected) and event.get("worker_digest") == expected and
                      event.get("policy") == (old if stage == "first_sync" else new))
        elif stage in ("rollout", "resumed_rollout"):
            ids = event.get("trajectory_ids")
            passed = (event.get("policy") == (old if stage == "rollout" else new) and
                      isinstance(ids, list) and len(ids) == spec["group_size"] and
                      all(isinstance(i, str) and i.strip() for i in ids) and len(set(ids)) == len(ids))
            if stage == "resumed_rollout" and passed:
                passed = not set(ids).intersection(events[3]["trajectory_ids"])
        elif stage == "score":
            ids = events[3]["trajectory_ids"]
            scores = event.get("rewards")
            delta = event.get("max_logprob_abs_delta")
            passed = (event.get("policy") == old and isinstance(scores, dict) and set(scores) == set(ids)
                      and all(_finite(x) for x in scores.values())
                      and _finite(delta) and 0 <= delta <= spec["max_logprob_abs_delta"])
            for required, name in (("requires_reference", "reference_logprobs"), ("requires_critic", "values")):
                if spec[required]:
                    values = event.get(name)
                    passed = (passed and isinstance(values, dict) and set(values) == set(ids)
                              and all(_finite(x) for x in values.values()))
        else:
            passed = (event.get("source_policy") == old and event.get("policy") == new
                      and _finite(event.get("loss")) and event.get("optimizer_stepped") is True
                      and _hash(event.get("actor_digest")) and event["actor_digest"] != events[1]["actor_digest"])
        if not passed:
            status, reason = "blocked", f"evidence does not satisfy {stage}"
            break
        completed.append(stage)
    if len(completed) == len(STAGES):
        status, reason = "canary_observed", "one complete update and consumption of its new policy"
    return {"status": status, "completed": completed, "next_stage": next(iter(STAGES[len(completed):]), None),
            "reason": reason, "trace_sha256": canonical_hash(trace), "spec_sha256": canonical_hash(spec),
            "evidence_scope": "adapter-reported single-run synchronous canary; reward quality needs separate evaluation"}
