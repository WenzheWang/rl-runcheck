"""Behavioral contracts for the synthetic discrete-event reference model."""

import copy
import json
import unittest

from rl_fault_proxy.resilience.scenarios import SCENARIOS, make_scenario
from rl_fault_proxy.resilience.simulator import run_scenario


class SimulatorTests(unittest.TestCase):
    def test_all_safe_scenarios_complete_with_injected_fault(self):
        for name in SCENARIOS:
            with self.subTest(name=name):
                result = run_scenario(make_scenario(name))
                report = result["report"]
                self.assertEqual(report["origin"], "synthetic")
                self.assertEqual(report["verdict"], "pass", report)
                self.assertEqual(report["metrics"]["completed_groups"], 2)
                self.assertEqual(report["metrics"]["effective_updates"], 2)
                self.assertEqual(report["metrics"]["faults_injected"], int(name != "normal"))
                self.assertTrue(all(c["passed"] for c in report["checks"]))
                self.assertLessEqual(len(result["events"]), result["scenario"]["max_events"])
                json.dumps(result, allow_nan=False)

    def test_replay_is_deterministic_and_input_is_unchanged(self):
        scenario = make_scenario("domain_partition", seed=23)
        original = copy.deepcopy(scenario)
        first = run_scenario(scenario)
        self.assertEqual(scenario, original)
        self.assertEqual(first, run_scenario(scenario))
        other = run_scenario(make_scenario("domain_partition", seed=24))
        self.assertEqual(other["report"]["verdict"], "pass")
        self.assertNotEqual(first["events"], other["events"])

    def test_stale_completion_is_rejected_and_unsafe_is_caught(self):
        scenario = make_scenario("stale_completion")
        safe = run_scenario(scenario)
        self.assertTrue(any(e["event"] == "attempt_rejected" and
                            e["reason"] == "stale_generation" for e in safe["events"]))
        unsafe = run_scenario(scenario, unsafe="disable_fencing")
        self.assertEqual(unsafe["report"]["verdict"], "anomaly")
        checks = {c["name"]: c["passed"] for c in unsafe["report"]["checks"]}
        self.assertFalse(checks["stale_generation_fenced"])
        self.assertEqual(unsafe["report"]["metrics"]["faults_injected"], 1)

    def test_weight_ack_gate_and_unsafe_publication(self):
        scenario = make_scenario("weight_interrupt")
        safe = run_scenario(scenario)
        self.assertEqual(safe["report"]["verdict"], "pass")
        unsafe = run_scenario(scenario, unsafe="publish_before_ack")
        self.assertEqual(unsafe["report"]["verdict"], "anomaly")
        checks = {c["name"]: c["passed"] for c in unsafe["report"]["checks"]}
        self.assertFalse(checks["weight_ack_before_publish"])
        published = next(e for e in unsafe["events"] if e["event"] == "weight_published")
        self.assertNotEqual(set(published["acked_receivers"]),
                            set(published["required_receivers"]))

    def test_recovery_uses_durable_prefix_and_catches_corruption(self):
        interrupted = run_scenario(make_scenario("sampler_exit"))
        self.assertGreater(interrupted["report"]["metrics"]["lost_tokens"], 0)
        attempts = [e for e in interrupted["events"] if e["event"] == "attempt_started"
                    and e["candidate_id"] == "g0-c0"]
        self.assertGreaterEqual(len(attempts), 2)
        corrupted = run_scenario(make_scenario("prefix_corruption"))
        self.assertEqual(corrupted["report"]["metrics"]["corruptions_detected"], 1)
        self.assertEqual(corrupted["report"]["verdict"], "pass")
        later = [e for e in corrupted["events"] if e["event"] == "attempt_started"
                 and e["candidate_id"] == "g0-c0" and e["tick"] > 8]
        self.assertTrue(later)
        self.assertEqual(later[0]["resumed_tokens"], 0)

    def test_store_outage_retries_write_before_worker_recovery(self):
        result = run_scenario(make_scenario("prefix_store_unavailable"))
        self.assertEqual(result["report"]["verdict"], "pass")
        self.assertTrue(any(e["event"] == "prefix_write_retried" for e in result["events"]))
        self.assertTrue(any(e["event"] == "worker_recovered" for e in result["events"]))

    def test_partition_affects_two_workers(self):
        result = run_scenario(make_scenario("domain_partition"))
        fault = next(e for e in result["events"] if e["event"] == "fault_injected")
        self.assertEqual(set(fault["affected"]), {"w0", "w1"})
        names = [e["event"] for e in result["events"]]
        self.assertIn("network_partitioned", names)
        self.assertIn("network_restored", names)
        self.assertLess(names.index("network_partitioned"), names.index("watchdog_timeout"))
        self.assertLess(names.index("watchdog_timeout"), names.index("network_restored"))
        self.assertEqual(result["report"]["verdict"], "pass")

    def test_hang_requires_watchdog_to_advance_generation(self):
        result = run_scenario(make_scenario("sampler_hang"))
        names = [e["event"] for e in result["events"]]
        self.assertLess(names.index("worker_stalled"), names.index("watchdog_timeout"))
        self.assertLess(names.index("watchdog_timeout"), names.index("worker_recovered"))
        self.assertEqual(result["report"]["verdict"], "pass")

    def test_trainer_restore_preserves_consumption_ledger(self):
        result = run_scenario(make_scenario("trainer_exit"))
        self.assertEqual(result["report"]["verdict"], "pass")
        restored = [e for e in result["events"] if e["event"] == "trainer_restored"]
        self.assertEqual(len(restored), 1)
        self.assertEqual(restored[0]["state"],
                         {"model_version": 1, "optimizer_steps": 1, "consumed": ["g1"]})
        updates = [e for e in result["events"] if e["event"] == "trainer_update"]
        self.assertEqual(len({e["group_id"] for e in updates}), 2)
        self.assertEqual(updates[-1]["model_version"], 2)
        self.assertEqual(updates[-1]["optimizer_steps"], 2)
        self.assertEqual(set(updates[-1]["consumed"]), {"g0", "g1"})

    def test_untriggered_fault_and_budgets_are_uncovered(self):
        late = make_scenario("sampler_exit")
        late["fault"]["at_tick"] = 90
        self.assertEqual(run_scenario(late)["report"]["verdict"], "uncovered")
        for limit, value in (("max_events", 2), ("max_ticks", 2)):
            with self.subTest(limit=limit):
                scenario = make_scenario("normal")
                scenario[limit] = value
                result = run_scenario(scenario)
                self.assertEqual(result["report"]["verdict"], "uncovered")
                self.assertTrue(result["report"]["uncovered"])

    def test_bad_configuration_rejected(self):
        bad = []
        base = make_scenario("normal")
        for field, value in (("seed", True), ("max_events", -1), ("max_ticks", 10001),
                             ("groups", []), ("workers", []), ("required_receivers", [])):
            variant = copy.deepcopy(base)
            variant[field] = value
            bad.append(variant)
        variant = copy.deepcopy(base)
        variant["unexpected"] = 1
        bad.append(variant)
        variant = copy.deepcopy(base)
        variant["groups"][0]["candidates"][0]["tokens"] = 33
        bad.append(variant)
        for variant in bad:
            with self.subTest(variant=variant):
                with self.assertRaises(ValueError):
                    run_scenario(variant)
        with self.assertRaises(ValueError):
            make_scenario("unknown")
        with self.assertRaises(ValueError):
            run_scenario(base, unsafe="unknown")


if __name__ == "__main__":
    unittest.main()
