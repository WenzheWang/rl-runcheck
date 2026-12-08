"""Adversarial configurations and independent-ledger counterexamples."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from rl_fault_proxy.resilience.cli import main, replay_bundle, write_bundle
from rl_fault_proxy.resilience.scenarios import make_scenario
from rl_fault_proxy.resilience.simulator import _check, run_scenario


class ResilienceBoundaryTests(unittest.TestCase):
    def test_unloaded_policy_cannot_pass(self):
        scenario = make_scenario("normal")
        scenario["groups"][0]["policy_version"] = 2
        try:
            result = run_scenario(scenario)
        except ValueError:
            return
        self.assertNotEqual(result["report"]["verdict"], "pass")

    def test_idle_target_does_not_cover_sampling_fault(self):
        for name in ("sampler_exit", "sampler_hang", "stale_completion"):
            with self.subTest(name=name):
                scenario = make_scenario(name)
                scenario["groups"] = [scenario["groups"][0]]
                scenario["groups"][0]["candidates"] = [scenario["groups"][0]["candidates"][0]]
                scenario["fault"]["target"] = "w1"
                result = run_scenario(scenario)
                self.assertEqual(result["report"]["verdict"], "uncovered")

    def test_late_trainer_and_prefix_faults_are_uncovered(self):
        for name in ("trainer_exit", "prefix_corruption"):
            with self.subTest(name=name):
                scenario = make_scenario(name)
                scenario["fault"]["at_tick"] = 90
                self.assertEqual(run_scenario(scenario)["report"]["verdict"], "uncovered")

    def test_partition_requires_two_actively_affected_workers(self):
        scenario = make_scenario("domain_partition")
        scenario["groups"] = [scenario["groups"][0]]
        scenario["groups"][0]["candidates"] = [scenario["groups"][0]["candidates"][0]]
        self.assertEqual(run_scenario(scenario)["report"]["verdict"], "uncovered")

    def test_complete_durable_prefix_can_resubmit_lost_completion(self):
        scenario = make_scenario("domain_partition")
        scenario["fault"]["at_tick"] = 7
        for group in scenario["groups"]:
            for candidate in group["candidates"]:
                candidate["tokens"] = 2
        result = run_scenario(scenario)
        self.assertTrue(any(e["event"] == "message_delayed" for e in result["events"]))
        self.assertTrue(any(e["event"] == "attempt_started" and e["resumed_tokens"] == 2
                            for e in result["events"]))
        self.assertEqual(result["report"]["verdict"], "pass", result["report"])
        self.assertEqual(result["report"]["metrics"]["effective_updates"], 2)

    def test_store_outage_pass_requires_a_write_observing_the_outage(self):
        for seed in range(8):
            scenario = make_scenario("prefix_store_unavailable", seed)
            scenario["fault"]["at_tick"] = 5
            result = run_scenario(scenario)
            observed = any(e["event"] == "prefix_write_retried" for e in result["events"])
            if result["report"]["verdict"] == "pass":
                self.assertTrue(observed)
            else:
                self.assertEqual(result["report"]["verdict"], "uncovered")

    def test_stale_completion_targets_a_still_inflight_candidate(self):
        scenario = make_scenario("stale_completion")
        scenario["groups"][0]["candidates"][0]["tokens"] = 1
        scenario["fault"]["at_tick"] = 7
        result = run_scenario(scenario)
        self.assertEqual(result["report"]["verdict"], "pass")
        rejected = [e for e in result["events"] if e["event"] == "attempt_rejected"]
        self.assertTrue(any(e["candidate_id"] == "g1-c0" for e in rejected))
        self.assertFalse(any(e["candidate_id"] == "g0-c0" for e in rejected))

    def test_checker_reconstructs_generation_instead_of_trusting_message(self):
        scenario = make_scenario("stale_completion")
        result = run_scenario(scenario, unsafe="disable_fencing")
        events = copy.deepcopy(result["events"])
        changed = False
        for event in events:
            if event["event"] == "message_accepted" and event["stale"]:
                event["current_generation"] = event["generation"]
                event["stale"] = False
                changed = True
        self.assertTrue(changed)
        report = _check(scenario, events, "disable_fencing", False, result["report"]["metrics"]["virtual_ticks"])
        self.assertFalse(next(c["passed"] for c in report["checks"] if c["name"] == "stale_generation_fenced"))

    def test_checker_rejects_duplicate_group_members(self):
        scenario = make_scenario("normal")
        result = run_scenario(scenario)
        events = copy.deepcopy(result["events"])
        event = next(e for e in events if e["event"] == "group_completed")
        event["candidates"].append(event["candidates"][0])
        report = _check(scenario, events, None, False, result["report"]["metrics"]["virtual_ticks"])
        self.assertFalse(next(c["passed"] for c in report["checks"] if c["name"] == "group_atomicity"))

    def test_corruption_metric_requires_observed_detection(self):
        result = run_scenario(make_scenario("prefix_corruption"))
        detections = [e for e in result["events"] if e["event"] == "prefix_corruption_detected"]
        self.assertTrue(detections)
        self.assertEqual(result["report"]["metrics"]["corruptions_detected"], len(detections))

    def test_replay_recomputes_human_facing_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index, name in enumerate(("report.md", "timeline.svg")):
                bundle = root / str(index)
                write_bundle(run_scenario(make_scenario("normal")), bundle)
                path = bundle / name
                path.write_bytes(path.read_bytes() + b"\nforged output\n")
                receipt_path = bundle / "manifest.json"
                receipt = json.loads(receipt_path.read_text())
                receipt["files"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
                receipt_path.write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError, "execution mismatch"):
                    replay_bundle(bundle, root / f"replay-{index}")

    def test_campaign_seed_overflow_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "campaign"
            self.assertEqual(main(["campaign", "--seeds", "2", "--seed-start", str(2**32 - 1), "--out", str(out)]), 2)
            self.assertFalse(out.exists())
