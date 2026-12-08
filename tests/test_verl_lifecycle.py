import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.verl_lifecycle import replay


def _lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class VerlLifecycleTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.spec = {"schema_version": 1, "expected_steps": 100, "group_size": 1, "reference": False,
                     "algorithm": "ppo", "segments": ["first"], "parent_jobs": ["1", "2"]}
        (self.root / "sacct.psv").write_text(
            "JobID|State|ElapsedRaw|AllocTRES\n1|COMPLETED|10|cpu=1,gres/gpu=1\n2|FAILED|7|cpu=1,gres/gpu=1\n"
        )

    def write_segment(self, *, critic=True, wrong_mask=False, misordered=False, logged_seconds=6.0):
        segment = self.root / "first"
        (segment / "events").mkdir(parents=True, exist_ok=True)
        clock = {"job_id": "1", "origin_epoch_ns": 200}
        (segment / "run-clock.json").write_text(json.dumps(clock))
        (segment / "exit.json").write_text(json.dumps({"job_id": "1", "phase": "complete", "exit_code": 0}))
        scalars = {"training/global_step": 1, "timing_s/step": logged_seconds, "actor/grad_norm": 0.5,
                   "critic/grad_norm": 0.75, "critic/rewards/mean": 0.2}
        _lines(segment / "metrics.jsonl", [{"step": 1, "data": scalars}])
        events = [{"kind": "observer_origin", "origin_ns": 200}]
        for label, start, end in (("step", 1, 7), ("gen", 1, 2), ("values", 2, 2.5), ("adv", 2.5, 3),
                                  ("update_critic", 3, 4), ("update_actor", 4, 5), ("update_weights", 5, 7)):
            if misordered and label == "gen":
                start, end = 5, 6
            events.append({"kind": "span", "name": label, "status": "success", "start_s": start, "end_s": end})
        events.append({"kind": "optimizer_step", "at_s": 4.5})
        if critic:
            events.append({"kind": "optimizer_step", "at_s": 3.5})
        events.append({"kind": "actor_update_return", "commit_s": 4.9, "global_step": 1})
        sample = {"sample_id": "a", "group_id": "b", "response_len": 2, "min_policy_version": 0,
                  "max_policy_version": 0}
        events.append({"kind": "generation_ready", "ready_s": 1.9, **sample})
        events.append({"kind": "committed_usage", "global_step": 1, "commit_s": 4.9, "is_padding": False,
                       "active_tokens": 1 if wrong_mask else 2, "active_ranges": [[0, 2]], **sample})
        _lines(segment / "events" / "rl_obs_9.jsonl",
               [{"observer_schema": 1, "source_head": "case", "pid": 9, "event": event} for event in events])

    def test_replays_update_keeps_retry_cost_and_fails_hundred_step_coverage(self):
        self.write_segment()
        result = replay(self.root, self.spec)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["verified_steps"], 1)
        self.assertEqual(result["totals"]["actor_optimizer_calls"], 1)
        self.assertEqual(result["totals"]["critic_optimizer_calls"], 1)
        self.assertEqual(result["totals"]["active_response_tokens"], 2)
        self.assertEqual(result["allocations"]["summary"]["total_device_seconds"], 17)
        self.spec["expected_steps"] = 1
        self.assertEqual(replay(self.root, self.spec)["status"], "complete")

    def test_rejects_critic_metric_without_optimizer_event(self):
        self.write_segment(critic=False)
        with self.assertRaisesRegex(ContractError, "critic optimizer call"):
            replay(self.root, self.spec)

    def test_rejects_inconsistent_mask(self):
        self.write_segment(wrong_mask=True)
        with self.assertRaisesRegex(ContractError, "response mask"):
            replay(self.root, self.spec)

    def test_requires_phase_order_and_recomputes_elapsed_seconds(self):
        self.write_segment(misordered=True)
        with self.assertRaisesRegex(ContractError, "phase gen does not precede values"):
            replay(self.root, self.spec)
        self.write_segment(logged_seconds=99)
        step = replay(self.root, self.spec)["steps"][0]
        self.assertEqual(step["step_seconds"], 6)
        self.assertEqual(step["logged_step_seconds"], 99)
