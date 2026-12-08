"""Bounded discrete-event reference model with a separate event-ledger checker.

This module models state transitions, not framework RPC or numerical training.
All event times are virtual ticks. Equal-tick/equal-priority order varies with
the scenario seed, then has a stable insertion-sequence tie-break. Faults use
strictly higher priority than ordinary events at their tick.
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import json
import random
from typing import Any

from .scenarios import SCENARIOS

_UNSAFE = {None, "disable_fencing", "publish_before_ack"}
_FAULTS = set(SCENARIOS) - {"normal"}
_ROOT_KEYS = {"name", "seed", "max_events", "max_ticks", "workers",
              "required_receivers", "groups", "fault"}


def _tokens(cid: str, length: int) -> list[int]:
    """Small deterministic token payloads; no model inference is simulated."""
    return [int(hashlib.sha256(f"{cid}:{i}".encode()).hexdigest()[:8], 16) % 32000
            for i in range(1, length + 1)]


def _checksum(tokens: list[int]) -> str:
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def _keys(value: Any, expected: set[str], where: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{where} must have exactly {sorted(expected)}")


def _integer(value: Any, where: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{where} must be an integer in [{lo}, {hi}]")
    return value


def _identifier(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 64 or not all(
            c.isascii() and (c.isalnum() or c in "-_") for c in value):
        raise ValueError(f"{where} must be a short ASCII identifier")
    return value


def _validate(data: Any, unsafe: Any) -> None:
    if not (unsafe is None or isinstance(unsafe, str)) or unsafe not in _UNSAFE:
        raise ValueError("unsupported unsafe control")
    _keys(data, _ROOT_KEYS, "scenario")
    name = data["name"]
    if not isinstance(name, str) or name not in SCENARIOS:
        raise ValueError("unknown scenario")
    _integer(data["seed"], "seed", 0, 2**32 - 1)
    _integer(data["max_events"], "max_events", 0, 10000)
    _integer(data["max_ticks"], "max_ticks", 0, 10000)
    workers = data["workers"]
    if not isinstance(workers, list) or not 1 <= len(workers) <= 8:
        raise ValueError("workers must contain 1-8 entries")
    worker_ids, domains = set(), set()
    for worker in workers:
        _keys(worker, {"id", "domain"}, "worker")
        wid = _identifier(worker["id"], "worker.id")
        domain = _identifier(worker["domain"], "worker.domain")
        if wid in worker_ids:
            raise ValueError("duplicate worker")
        worker_ids.add(wid)
        domains.add(domain)
    receivers = data["required_receivers"]
    if not isinstance(receivers, list) or not 1 <= len(receivers) <= 8:
        raise ValueError("required_receivers must contain 1-8 entries")
    receiver_ids = [_identifier(x, "receiver") for x in receivers]
    if len(set(receiver_ids)) != len(receiver_ids):
        raise ValueError("duplicate receiver")
    groups = data["groups"]
    if not isinstance(groups, list) or not 1 <= len(groups) <= 8:
        raise ValueError("groups must contain 1-8 entries")
    group_ids, candidate_ids = set(), set()
    for group in groups:
        _keys(group, {"id", "policy_version", "candidates"}, "group")
        gid = _identifier(group["id"], "group.id")
        if gid in group_ids:
            raise ValueError("duplicate group")
        group_ids.add(gid)
        _integer(group["policy_version"], "policy_version", 1, 1)
        candidates = group["candidates"]
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 8:
            raise ValueError("candidates must contain 1-8 entries")
        for candidate in candidates:
            _keys(candidate, {"id", "tokens"}, "candidate")
            cid = _identifier(candidate["id"], "candidate.id")
            if cid in candidate_ids:
                raise ValueError("duplicate candidate")
            candidate_ids.add(cid)
            _integer(candidate["tokens"], "tokens", 1, 32)
    fault = data["fault"]
    if name == "normal":
        if fault is not None:
            raise ValueError("normal scenario has no fault")
    else:
        _keys(fault, {"type", "target", "domain", "at_tick"}, "fault")
        if fault["type"] != name or name not in _FAULTS:
            raise ValueError("fault type must match scenario")
        target = _identifier(fault["target"], "fault.target")
        domain = _identifier(fault["domain"], "fault.domain")
        _integer(fault["at_tick"], "fault.at_tick", 0, 10000)
        if name in {"sampler_exit", "sampler_hang", "stale_completion"} and target not in worker_ids:
            raise ValueError("fault target is not a worker")
        if name == "domain_partition" and sum(w["domain"] == target for w in workers) < 2:
            raise ValueError("partition needs two workers in its domain")
        if name == "weight_interrupt" and target not in receiver_ids:
            raise ValueError("fault target is not a receiver")
        if name == "prefix_corruption" and target not in candidate_ids:
            raise ValueError("fault target is not a candidate")
        if name == "trainer_exit" and target != "trainer":
            raise ValueError("trainer fault target must be trainer")
        if name == "prefix_store_unavailable" and target != "prefix-store":
            raise ValueError("storage target must be prefix-store")
        if name == "domain_partition" and domain != target:
            raise ValueError("partition domain must match target")


class _Machine:
    def __init__(self, data: dict, unsafe: str | None):
        self.data = data
        self.unsafe = unsafe
        self.rng = random.Random(data["seed"])
        self.queue: list[tuple[int, int, int, int, str, dict]] = []
        self.serial = 0
        self.events: list[dict] = []
        self.tick = 0
        self.budget_exhausted = False
        self.workers = {w["id"]: {"domain": w["domain"], "generation": 1,
                                  "alive": True, "hung": False, "connected": True} for w in data["workers"]}
        self.delayed_messages: list[tuple[str, str, int]] = []
        self.candidates: dict[str, dict] = {}
        self.groups: dict[str, dict] = {}
        for group in data["groups"]:
            self.groups[group["id"]] = {"policy": group["policy_version"],
                                         "members": [c["id"] for c in group["candidates"]],
                                         "completed": False}
            for index, candidate in enumerate(group["candidates"]):
                self.candidates[candidate["id"]] = {
                    "group": group["id"], "policy": group["policy_version"],
                    "required": candidate["tokens"],
                    "worker": data["workers"][index % len(data["workers"])]["id"],
                    "journal": [], "committed": False, "attempt": 0}
        self.acks: set[str] = set()
        self.active_weight = 0
        self.fault_done = False
        self.store_until = -1
        self.checkpoint = {"model_version": 0, "optimizer_steps": 0, "consumed": []}
        self.trainer = copy.deepcopy(self.checkpoint)
        self.trainer_alive = True
        self.generated = 0
        self.persisted = 0
        self.lost = 0
        self.recoveries = 0
        self.detected_corruptions: set[tuple[str, int]] = set()

    def schedule(self, tick: int, kind: str, *, priority: int = 5, **payload: Any) -> None:
        self.serial += 1
        tie_order = self.rng.getrandbits(64)
        heapq.heappush(self.queue, (tick, priority, tie_order, self.serial, kind, payload))

    def emit(self, event: str, **fields: Any) -> None:
        self.events.append({"tick": self.tick, "seq": len(self.events), "event": event, **fields})

    def _valid_prefix(self, cid: str) -> int:
        journal = self.candidates[cid]["journal"]
        for index in range(len(journal) - 1, -1, -1):
            item = journal[index]
            observed = _checksum(item["tokens"])
            if len(item["tokens"]) == item["length"] and item["checksum"] == observed:
                return item["length"]
            identity = (cid, index)
            if identity not in self.detected_corruptions:
                self.detected_corruptions.add(identity)
                self.emit("prefix_corruption_detected", candidate_id=cid, entry_id=index,
                          length=item["length"], expected_checksum=item["checksum"], observed_checksum=observed)
        return 0

    def _restart(self, wid: str) -> None:
        worker = self.workers[wid]
        worker["generation"] += 1
        worker["alive"] = False
        worker["hung"] = False
        self.emit("worker_isolated", worker_id=wid, generation=worker["generation"] - 1)
        self.schedule(self.tick + 2, "worker_recover", worker_id=wid)

    def _attempt(self, cid: str) -> None:
        candidate = self.candidates[cid]
        if candidate["committed"]:
            return
        wid = candidate["worker"]
        worker = self.workers[wid]
        if not worker["alive"] or worker["hung"] or not worker["connected"] or not self.active_weight:
            return
        candidate["attempt"] += 1
        durable = self._valid_prefix(cid)
        self.emit("attempt_started", candidate_id=cid, group_id=candidate["group"],
                  worker_id=wid, generation=worker["generation"],
                  attempt=candidate["attempt"], resumed_tokens=durable,
                  policy_version=candidate["policy"])
        if durable == candidate["required"]:
            # Completed data may be durable even if its completion ACK was lost.
            # Re-submit that completion under the new generation, without trying
            # to generate beyond the declared response length.
            self.schedule(self.tick + 1, "resume_complete", candidate_id=cid,
                          worker_id=wid, generation=worker["generation"])
        else:
            self.schedule(self.tick + 1, "generate", candidate_id=cid,
                          worker_id=wid, generation=worker["generation"],
                          length=durable + 1)

    def _fault(self) -> None:
        fault = self.data["fault"]
        if self.fault_done or fault is None:
            return
        name = fault["type"]
        target = fault["target"]
        if name in {"sampler_exit", "sampler_hang", "domain_partition",
                    "prefix_store_unavailable", "stale_completion"}:
            active_workers = {c["worker"] for c in self.candidates.values()
                              if c["attempt"] > 0 and not c["committed"]}
            affected_workers = ({w for w, state in self.workers.items() if state["domain"] == target}
                                if name == "domain_partition" else set(self.workers)
                                if name == "prefix_store_unavailable" else {target})
            minimum = 2 if name == "domain_partition" else 1
            if len(active_workers & affected_workers) < minimum:
                self.emit("fault_uncovered", reason="target has insufficient active sampling work")
                return
        if name == "weight_interrupt" and (self.active_weight or target in self.acks):
            self.emit("fault_uncovered", reason="weight transfer phase already ended")
            return
        if name == "prefix_corruption" and (not self.candidates[target]["journal"]
                                            or self.candidates[target]["committed"]):
            self.emit("fault_uncovered", reason="no active persisted prefix to recover")
            return
        if name == "trainer_exit" and len(self.trainer["consumed"]) == len(self.groups):
            self.emit("fault_uncovered", reason="all training work already completed")
            return
        self.fault_done = True
        affected = [target]
        if name == "domain_partition":
            affected = [w for w, state in self.workers.items() if state["domain"] == target]
        self.emit("fault_injected", fault_type=name, target=target,
                  domain=fault["domain"], affected=affected)
        if name == "sampler_hang":
            self.workers[target]["hung"] = True
            self.emit("worker_stalled", worker_id=target,
                      generation=self.workers[target]["generation"])
            self.schedule(self.tick + 2, "watchdog_timeout", worker_id=target)
        elif name == "domain_partition":
            # Processes remain alive and can finish computation, while their
            # completion messages are withheld. Watchdogs independently fence
            # them; healing may release obsolete messages afterwards.
            for wid in affected:
                self.workers[wid]["connected"] = False
                self.schedule(self.tick + 2, "watchdog_timeout", worker_id=wid)
            self.emit("network_partitioned", domain=target, affected=affected)
            self.schedule(self.tick + 3, "domain_heal", affected=affected, domain=target)
        elif name in {"sampler_exit", "stale_completion"}:
            for wid in affected:
                old_generation = self.workers[wid]["generation"]
                self._restart(wid)
                if name == "stale_completion":
                    cid = next((c for c, x in self.candidates.items()
                                if x["worker"] == wid and x["attempt"] > 0 and not x["committed"]), None)
                    if cid is not None:
                        self.schedule(self.tick + 2, "stale_message", candidate_id=cid,
                                      worker_id=wid, generation=old_generation)
        elif name == "prefix_store_unavailable":
            self.store_until = self.tick + 3
            self.emit("store_unavailable", domain=fault["domain"], until_tick=self.store_until)
            # Let the in-flight write encounter the outage before isolating workers.
            self.schedule(self.tick + 1, "store_isolate")
        elif name == "weight_interrupt":
            self.emit("weight_transfer_interrupted", receiver_id=target)
            if self.unsafe == "publish_before_ack":
                self._publish()
            self.schedule(self.tick + 2, "weight_retry", receiver_id=target)
        elif name == "prefix_corruption":
            journal = self.candidates[target]["journal"]
            if journal:
                journal[-1]["tokens"][-1] ^= 1
                self.emit("prefix_corrupted", candidate_id=target,
                          length=journal[-1]["length"], entry_id=len(journal) - 1,
                          token_ids=list(journal[-1]["tokens"]), checksum=journal[-1]["checksum"])
                wid = self.candidates[target]["worker"]
                self._restart(wid)
        elif name == "trainer_exit":
            self.trainer_alive = False
            self.emit("trainer_stopped", checkpoint=copy.deepcopy(self.checkpoint))
            self.schedule(self.tick + 2, "trainer_recover")

    def _publish(self) -> None:
        if self.active_weight:
            return
        self.active_weight = 1
        self.emit("weight_published", version=1, required_receivers=list(self.data["required_receivers"]),
                  acked_receivers=sorted(self.acks))
        for cid in self.candidates:
            self.schedule(self.tick + 1, "attempt", candidate_id=cid)

    def _commit(self, cid: str, wid: str, generation: int) -> None:
        candidate = self.candidates[cid]
        if not self.workers[wid]["connected"]:
            message = (cid, wid, generation)
            if message not in self.delayed_messages:
                self.delayed_messages.append(message)
                self.emit("message_delayed", candidate_id=cid, worker_id=wid, generation=generation)
            return
        current = self.workers[wid]["generation"]
        stale = generation != current
        if stale and self.unsafe != "disable_fencing":
            self.emit("attempt_rejected", candidate_id=cid, worker_id=wid,
                      generation=generation, current_generation=current, reason="stale_generation")
            return
        self.emit("message_accepted", candidate_id=cid, worker_id=wid,
                  generation=generation, current_generation=current, stale=stale)
        if candidate["committed"]:
            self.emit("candidate_duplicate_ignored", candidate_id=cid)
            return
        candidate["committed"] = True
        self.emit("candidate_committed", candidate_id=cid, group_id=candidate["group"],
                  worker_id=wid, generation=generation, required_tokens=candidate["required"],
                  durable_tokens=self._valid_prefix(cid), policy_version=candidate["policy"])
        group = self.groups[candidate["group"]]
        if all(self.candidates[member]["committed"] for member in group["members"]):
            group["completed"] = True
            self.emit("group_completed", group_id=candidate["group"],
                      candidates=list(group["members"]), policy_version=group["policy"])
            self.schedule(self.tick + 1, "trainer_update", group_id=candidate["group"])

    def run(self) -> dict:
        if self.data["max_events"] == 0:
            self.budget_exhausted = True
            return {"scenario": copy.deepcopy(self.data), "events": [],
                    "report": _check(self.data, [], self.unsafe, True, 0)}
        self.emit("weight_staged", version=1, required_receivers=list(self.data["required_receivers"]))
        for index, rid in enumerate(self.data["required_receivers"]):
            self.schedule(1 + 2 * index, "weight_ack", receiver_id=rid)
        if self.data["fault"]:
            self.schedule(self.data["fault"]["at_tick"], "fault", priority=0)
        while self.queue:
            tick, _, _, _, kind, payload = heapq.heappop(self.queue)
            if tick > self.data["max_ticks"] or len(self.events) >= self.data["max_events"]:
                self.budget_exhausted = True
                break
            self.tick = tick
            self.step(kind, payload)
            if len(self.events) > self.data["max_events"]:
                self.events = self.events[:self.data["max_events"]]
                self.budget_exhausted = True
                break
        return {"scenario": copy.deepcopy(self.data), "events": self.events,
                "report": _check(self.data, self.events, self.unsafe,
                                 self.budget_exhausted, self.tick)}

    def step(self, kind: str, p: dict) -> None:
        if kind == "fault":
            self._fault()
        elif kind == "weight_ack":
            rid = p["receiver_id"]
            if self.data["name"] == "weight_interrupt" and self.fault_done and rid == self.data["fault"]["target"]:
                return
            self.acks.add(rid)
            self.emit("weight_ack", receiver_id=rid, version=1)
            if self.acks == set(self.data["required_receivers"]):
                self._publish()
        elif kind == "weight_retry":
            self.emit("weight_transfer_retried", receiver_id=p["receiver_id"])
            self.acks.add(p["receiver_id"])
            self.emit("weight_ack", receiver_id=p["receiver_id"], version=1)
            if self.acks == set(self.data["required_receivers"]):
                self._publish()
            self.recoveries += 1
            self.emit("recovery_completed", component="weight-plane")
        elif kind == "attempt":
            self._attempt(p["candidate_id"])
        elif kind == "resume_complete":
            self._commit(p["candidate_id"], p["worker_id"], p["generation"])
        elif kind == "worker_recover":
            wid = p["worker_id"]
            self.workers[wid]["alive"] = True
            self.emit("worker_recovered", worker_id=wid, generation=self.workers[wid]["generation"])
            for cid, candidate in self.candidates.items():
                if candidate["worker"] == wid and not candidate["committed"]:
                    self._attempt(cid)
            self.recoveries += 1
            self.emit("recovery_completed", component=wid)
        elif kind == "store_isolate":
            for wid in self.workers:
                self._restart(wid)
        elif kind == "domain_heal":
            for wid in p["affected"]:
                self.workers[wid]["connected"] = True
            self.emit("network_restored", domain=p["domain"], affected=list(p["affected"]))
            messages, self.delayed_messages = self.delayed_messages, []
            for cid, wid, generation in messages:
                self.schedule(self.tick + 1, "stale_message", candidate_id=cid,
                              worker_id=wid, generation=generation)
        elif kind == "watchdog_timeout":
            wid = p["worker_id"]
            self.emit("watchdog_timeout", worker_id=wid,
                      generation=self.workers[wid]["generation"])
            self._restart(wid)
        elif kind == "generate":
            cid, wid, generation = p["candidate_id"], p["worker_id"], p["generation"]
            if (not self.workers[wid]["alive"] or self.workers[wid]["hung"]
                    or self.workers[wid]["generation"] != generation):
                return
            required = self.candidates[cid]["required"]
            if p["length"] > required or self.candidates[cid]["committed"]:
                return
            self.generated += 1
            self.emit("token_generated", candidate_id=cid, worker_id=wid,
                      generation=generation, length=p["length"], token_id=_tokens(cid, p["length"])[-1])
            self.schedule(self.tick + 1, "persist", **p)
        elif kind == "persist":
            cid, wid, generation = p["candidate_id"], p["worker_id"], p["generation"]
            if self.workers[wid]["hung"] and self.workers[wid]["generation"] == generation:
                self.emit("prefix_write_stalled", candidate_id=cid, worker_id=wid,
                          generation=generation, length=p["length"])
                self.lost += 1
                self.emit("volatile_token_lost", candidate_id=cid, worker_id=wid,
                          generation=generation, length=p["length"])
                return
            if self.workers[wid]["generation"] != generation or not self.workers[wid]["alive"]:
                self.lost += 1
                self.emit("volatile_token_lost", candidate_id=cid, worker_id=wid,
                          generation=generation, length=p["length"])
                return
            if self.tick < self.store_until:
                self.emit("prefix_write_retried", candidate_id=cid, length=p["length"])
                self.schedule(self.store_until, "persist", **p)
                return
            candidate = self.candidates[cid]
            previous = self._valid_prefix(cid)
            if p["length"] != previous + 1:
                self.emit("prefix_write_rejected", candidate_id=cid, length=p["length"],
                          durable_tokens=previous)
                return
            tokens = _tokens(cid, p["length"])
            checksum = _checksum(tokens)
            candidate["journal"].append({"length": p["length"], "tokens": tokens, "checksum": checksum})
            self.persisted += 1
            self.emit("prefix_persisted", candidate_id=cid, worker_id=wid,
                      generation=generation, length=p["length"], token_ids=list(tokens), checksum=checksum)
            if p["length"] == candidate["required"]:
                self._commit(cid, wid, generation)
            else:
                self.schedule(self.tick + 1, "generate", candidate_id=cid,
                              worker_id=wid, generation=generation, length=p["length"] + 1)
        elif kind == "stale_message":
            self._commit(p["candidate_id"], p["worker_id"], p["generation"])
        elif kind == "trainer_update":
            gid = p["group_id"]
            if not self.trainer_alive:
                self.schedule(self.tick + 1, "trainer_update", group_id=gid)
                return
            if gid in self.trainer["consumed"]:
                self.emit("trainer_duplicate_ignored", group_id=gid)
                return
            self.trainer["model_version"] += 1
            self.trainer["optimizer_steps"] += 1
            self.trainer["consumed"].append(gid)
            self.emit("trainer_update", group_id=gid, model_version=self.trainer["model_version"],
                      optimizer_steps=self.trainer["optimizer_steps"],
                      consumed=list(self.trainer["consumed"]))
            self.checkpoint = copy.deepcopy(self.trainer)
            self.emit("trainer_checkpoint", state=copy.deepcopy(self.checkpoint))
        elif kind == "trainer_recover":
            self.trainer = copy.deepcopy(self.checkpoint)
            self.trainer_alive = True
            self.emit("trainer_restored", state=copy.deepcopy(self.trainer))
            for gid, group in self.groups.items():
                if group["completed"] and gid not in self.trainer["consumed"]:
                    self.schedule(self.tick + 1, "trainer_update", group_id=gid)
            self.recoveries += 1
            self.emit("recovery_completed", component="trainer")


def _check(data: dict, events: list[dict], unsafe: str | None,
           budget_exhausted: bool, tick: int) -> dict:
    """Reconstruct obligations solely from input and the emitted event ledger."""
    checks: list[dict] = []
    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    required = set(data["required_receivers"])
    acks: set[str] = set()
    staged = False
    weight_ok = True
    stale_ok = True
    prefix_ok = True
    group_ok = True
    trainer_ok = True
    recovered_prefix_ok = True
    policy_ok = True
    active_weight = None
    generations = {w["id"]: 1 for w in data["workers"]}
    committed: dict[str, int] = {}
    durable: dict[str, int] = {}
    corrupted: set[str] = set()
    groups = {g["id"]: g for g in data["groups"]}
    candidates = {c["id"]: (g, c) for g in data["groups"] for c in g["candidates"]}
    complete: set[str] = set()
    consumed: list[str] = []
    checkpoint = {"model_version": 0, "optimizer_steps": 0, "consumed": []}
    updates = 0
    for event in events:
        kind = event["event"]
        if kind == "weight_staged":
            staged = True
        elif kind == "weight_ack":
            acks.add(event["receiver_id"])
        elif kind == "weight_published":
            weight_ok &= staged and required.issubset(acks)
            active_weight = event["version"]
        elif kind == "worker_isolated":
            wid = event["worker_id"]
            stale_ok &= event["generation"] == generations[wid]
            generations[wid] += 1
        elif kind == "worker_recovered":
            stale_ok &= event["generation"] == generations[event["worker_id"]]
        elif kind == "message_accepted":
            current = generations[event["worker_id"]]
            stale_ok &= event["generation"] == event["current_generation"] == current and not event["stale"]
        elif kind == "prefix_persisted":
            cid = event["candidate_id"]
            prefix_ok &= event["checksum"] == _checksum(event["token_ids"])
            prefix_ok &= event["token_ids"] == _tokens(cid, event["length"])
            prefix_ok &= event["length"] == durable.get(cid, 0) + 1
            durable[cid] = event["length"]
        elif kind == "prefix_corrupted":
            cid = event["candidate_id"]
            corrupted.add(cid)
            durable[cid] = event["length"] - 1
        elif kind == "attempt_started":
            cid = event["candidate_id"]
            recovered_prefix_ok &= event["resumed_tokens"] == durable.get(cid, 0)
            policy_ok &= event["policy_version"] == active_weight
        elif kind == "candidate_committed":
            cid = event["candidate_id"]
            group, candidate = candidates[cid]
            group_ok &= cid not in committed
            group_ok &= event["group_id"] == group["id"]
            group_ok &= event["policy_version"] == group["policy_version"]
            group_ok &= event["required_tokens"] == candidate["tokens"]
            group_ok &= event["durable_tokens"] == durable.get(cid, 0) == candidate["tokens"]
            committed[cid] = event["policy_version"]
        elif kind == "group_completed":
            gid = event["group_id"]
            group = groups[gid]
            members = {c["id"] for c in group["candidates"]}
            group_ok &= gid not in complete and set(event["candidates"]) == members
            group_ok &= len(event["candidates"]) == len(members)
            group_ok &= all(committed.get(cid) == group["policy_version"] for cid in members)
            complete.add(gid)
        elif kind == "trainer_update":
            gid = event["group_id"]
            updates += 1
            trainer_ok &= gid in complete and gid not in consumed
            consumed.append(gid)
            trainer_ok &= event["model_version"] == event["optimizer_steps"] == len(consumed)
            trainer_ok &= event["consumed"] == consumed
        elif kind == "trainer_checkpoint":
            state = event["state"]
            trainer_ok &= state["consumed"] == consumed
            trainer_ok &= state["model_version"] == state["optimizer_steps"] == len(consumed)
            checkpoint = copy.deepcopy(state)
        elif kind == "trainer_restored":
            trainer_ok &= event["state"] == checkpoint
            consumed = list(checkpoint["consumed"])
    check("weight_ack_before_publish", weight_ok, "Every required load ACK preceded publication")
    check("stale_generation_fenced", stale_ok, "No old-generation message was accepted")
    check("durable_prefix_integrity", prefix_ok, "Confirmed prefix lengths and checksums are consistent")
    check("resume_from_verified_prefix", recovered_prefix_ok, "Attempts resumed from verified durable prefixes")
    check("group_atomicity", group_ok, "Only complete unique policy-matched groups were committed")
    check("trainer_checkpoint_atomicity", trainer_ok, "Model, optimizer and consumed ledger restore together")
    check("sampling_weight_version", policy_ok, "Sampling policy matches the published loaded weight version")
    invariant_failed = any(not x["passed"] for x in checks)
    fault_count = sum(e["event"] == "fault_injected" for e in events)
    done = len(complete) == len(groups) and len(consumed) == len(groups)
    triggered = data["fault"] is None or fault_count == 1
    fault_index = next((i for i, e in enumerate(events) if e["event"] == "fault_injected"), len(events))
    after_fault = events[fault_index + 1:]
    required_fault_event = {
        "sampler_exit": "worker_recovered", "sampler_hang": "watchdog_timeout",
        "domain_partition": "network_restored", "prefix_store_unavailable": "prefix_write_retried",
        "weight_interrupt": "weight_transfer_retried", "stale_completion": "attempt_rejected",
        "prefix_corruption": "prefix_corruption_detected", "trainer_exit": "trainer_restored",
    }.get(data["name"])
    exercised = (data["fault"] is None or (triggered and any(
        e["event"] == required_fault_event for e in after_fault)))
    # The intentional stale-message mutant accepts the message instead of
    # rejecting it; that still exercises the relevant fault path and is anomaly.
    if data["name"] == "stale_completion" and unsafe == "disable_fencing":
        exercised = triggered and any(e["event"] == "message_accepted" and e.get("stale") for e in after_fault)
    if data["name"] == "trainer_exit":
        restored_index = next((i for i, e in enumerate(after_fault) if e["event"] == "trainer_restored"), len(after_fault))
        exercised &= any(e["event"] == "trainer_update" for e in after_fault[restored_index + 1:])
    check("fault_triggered", triggered, "Configured fault was injected exactly once")
    check("fault_path_exercised", exercised, "The affected fault path was observed, not only the injection command")
    check("work_completed", done, "All frozen groups received one effective trainer update")
    uncovered = []
    if budget_exhausted:
        uncovered.append("virtual event or tick budget exhausted")
    if not triggered:
        uncovered.append("configured fault was not triggered")
    if not exercised:
        uncovered.append("configured fault handling path was not exercised")
    if not done:
        uncovered.append("work was not completed")
    if data["name"] == "prefix_corruption" and not corrupted:
        uncovered.append("no persisted prefix was corrupted")
    verdict = "anomaly" if invariant_failed else "uncovered" if uncovered else "pass"
    metrics = {"faults_injected": fault_count, "completed_groups": len(complete),
               "effective_updates": len(consumed), "update_events": updates,
               "generated_tokens": sum(e["event"] == "token_generated" for e in events),
               "persisted_tokens": sum(e["event"] == "prefix_persisted" for e in events),
               "lost_tokens": sum(e["event"] == "volatile_token_lost" for e in events),
               "recovery_events": sum(e["event"] == "recovery_completed" for e in events),
               "virtual_ticks": tick, "event_count": len(events),
               "corruptions_detected": sum(e["event"] == "prefix_corruption_detected" for e in events)}
    return {"origin": "synthetic", "scenario": data["name"], "unsafe": unsafe,
            "verdict": verdict, "checks": checks, "metrics": metrics,
            "uncovered": uncovered,
            "limitations": ["Synthetic reference state machine only; no actual framework RPC, accelerator, numerical optimizer or reward validation."]}


def run_scenario(scenario: dict, *, unsafe: str | None = None) -> dict:
    """Run a finite synthetic scenario; reject malformed or unknown configuration."""
    _validate(scenario, unsafe)
    return _Machine(copy.deepcopy(scenario), unsafe).run()
