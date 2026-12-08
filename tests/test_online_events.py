import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rl_fault_proxy.checks import assess
from rl_fault_proxy.contracts import ContractError, canonical_hash, load_json, parse_json
from rl_fault_proxy.demo_events import create_demo
from rl_fault_proxy.online_events import import_event_trace
from rl_fault_proxy.planner import make_plan


class OnlineEventTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        paths = create_demo(self.root / "healthy")
        self.manifest = load_json(paths["manifest"])
        self.trace = paths["trace"]

    def records(self):
        return [json.loads(line) for line in self.trace.read_text().splitlines()]

    def write(self, records, resequence=False):
        if resequence:
            for seq, record in enumerate(records):
                record["seq"] = seq
        self.trace.write_text("".join(json.dumps(row) + "\n" for row in records))

    def evaluate(self):
        evidence, receipt = import_event_trace(self.manifest, self.trace)
        return evidence, receipt, assess(self.manifest, evidence)

    def test_rank_events_count_global_updates_once(self):
        evidence, receipt, report = self.evaluate()
        case = next(iter(evidence["cases"].values()))
        self.assertEqual(case["exposure"]["optimizer_updates"], 4)
        self.assertEqual(case["metrics"]["completed_online_cycle_count"], [4])
        self.assertEqual(case["metrics"]["protocol_error_count"], [0])
        self.assertEqual(len(case["metrics"]["train_nonfinite_count"]), 8)
        self.assertEqual([c["verdict"] for c in report["cases"]][:3], ["pass"] * 3)
        self.assertEqual(report["overall"], "uncovered")
        self.assertEqual(receipt["issues"], [])
        self.assertEqual(receipt["diagnostics"], [])
        self.assertEqual(receipt["artifacts"][0]["sha256"], hashlib.sha256(self.trace.read_bytes()).hexdigest())
        self.assertNotIn("full_optimizer", case["capabilities"])
        self.assertNotIn("backbone_update", case["capabilities"])
        self.assertEqual(make_plan(self.manifest)["event_contract"], self.manifest["event_contract"])

    def test_late_fault_detected_despite_rising_reward_and_short_exposure(self):
        paths = create_demo(self.root / "late", scenario="late_nonfinite")
        self.manifest, self.trace = load_json(paths["manifest"]), paths["trace"]
        evidence, _, report = self.evaluate()
        case = next(iter(evidence["cases"].values()))
        self.assertEqual(case["exposure"]["optimizer_updates"], 300)
        self.assertGreater(max(case["metrics"]["train_nonfinite_count"]), 0)
        reward = case["metrics"]["reward_mean"]
        self.assertTrue(all(a < b for a, b in zip(reward, reward[1:])))
        self.assertEqual(report["overall"], "anomaly")
        self.assertEqual(report["cases"][1]["verdict"], "anomaly")

    def test_initial_checkpoint_counter_is_not_observed_exposure(self):
        records = self.records()
        records[0]["payload"]["initial_optimizer_step"] = 100
        self.manifest["event_contract"]["initial_optimizer_step"] = 100
        records[0]["payload"]["manifest_sha256"] = canonical_hash(self.manifest)
        for row in records:
            if row["kind"] == "optimizer_step":
                row["payload"]["optimizer_step"] += 100
        self.write(records)
        evidence, _, report = self.evaluate()
        self.assertEqual(next(iter(evidence["cases"].values()))["exposure"]["optimizer_updates"], 4)
        self.assertEqual(report["cases"][0]["verdict"], "pass")

    def test_truncated_or_damaged_suffix_never_completes_trace(self):
        records = self.records()
        self.write(records[:-1])
        evidence, receipt, report = self.evaluate()
        case = next(iter(evidence["cases"].values()))
        self.assertEqual(case["metrics"]["trace_complete"], [None])
        self.assertEqual(report["cases"][0]["verdict"], "unknown")
        self.assertTrue(receipt["issues"])
        with self.trace.open("a") as stream:
            stream.write('{"seq":')
        self.assertEqual(self.evaluate()[2]["cases"][0]["verdict"], "unknown")

    def test_sequence_gap_stops_suffix_instead_of_inventing_training_errors(self):
        records = self.records()
        del records[3]
        self.write(records)
        evidence, receipt, report = self.evaluate()
        case = next(iter(evidence["cases"].values()))
        self.assertEqual(case["metrics"]["protocol_error_count"], [0])
        self.assertEqual(case["exposure"]["optimizer_updates"], 0)
        self.assertNotEqual(report["cases"][0]["verdict"], "pass")
        self.assertLess(receipt["accepted_records"], receipt["total_lines"])

    def test_valid_prior_fault_survives_later_framing_loss(self):
        records = self.records()
        optimizer = next(row for row in records if row["kind"] == "optimizer_step")
        optimizer["payload"]["nonfinite_count"] = 1
        records[-1]["seq"] += 1
        self.write(records)
        _, _, report = self.evaluate()
        self.assertEqual(report["cases"][1]["verdict"], "anomaly")

    def test_stale_rollout_and_sync_ack_are_observable(self):
        records = self.records()
        next(row for row in records if row["kind"] == "rollout" and row["payload"]["iteration"] == 1)["payload"]["policy_version"] = "p0"
        self.write(records)
        _, receipt, report = self.evaluate()
        self.assertEqual(report["cases"][2]["verdict"], "anomaly")
        self.assertTrue(any(d["code"] == "stale_rollout_policy" for d in receipt["diagnostics"]))

    def test_reward_mismatch_and_missing_rank_are_protocol_anomalies(self):
        records = self.records()
        next(row for row in records if row["kind"] == "reward")["payload"]["reward_id"] = "wrong-rule"
        self.write(records)
        self.assertEqual(self.evaluate()[2]["cases"][0]["verdict"], "anomaly")

    def test_completed_stream_missing_rank_not_a_successful_update(self):
        records = [row for row in self.records() if not (
            row["kind"] == "optimizer_step" and row["payload"]["iteration"] == 0 and row["payload"]["rank"] == 1)]
        self.write(records, resequence=True)
        evidence, _, report = self.evaluate()
        self.assertEqual(next(iter(evidence["cases"].values()))["exposure"]["optimizer_updates"], 0)
        self.assertEqual(report["cases"][0]["verdict"], "anomaly")

    def test_measurement_missing_values_are_not_imputed(self):
        records = self.records()
        optimizer = [row for row in records if row["kind"] == "optimizer_step"]
        del optimizer[0]["payload"]["measurements"]["grad_norm"]
        self.write(records)
        evidence, _, _ = self.evaluate()
        values = next(iter(evidence["cases"].values()))["metrics"]["train_grad_norm"]
        self.assertIsNone(values[0])
        self.assertEqual(len(values), 8)

    def test_binding_and_update_scope_mismatch_rejected(self):
        records = self.records()
        records[0]["payload"]["manifest_sha256"] = "0" * 64
        self.write(records)
        with self.assertRaisesRegex(ContractError, "SHA256 mismatch"):
            self.evaluate()

    def test_membership_and_reward_identity_cannot_shrink_after_plan(self):
        records = self.records()
        records[0]["payload"]["expected_train_ranks"] = [0]
        self.write(records)
        with self.assertRaisesRegex(ContractError, "frozen event_contract"):
            self.evaluate()
        records[0]["payload"]["expected_train_ranks"] = [0, 1]
        records[0]["payload"]["reward_id"] = "another-reward-implementation"
        self.write(records)
        with self.assertRaisesRegex(ContractError, "frozen event_contract"):
            self.evaluate()

    def test_mode_is_not_promoted_to_other_verification_types(self):
        for mode in ("F", "R", "L"):
            manifest = copy.deepcopy(self.manifest)
            manifest["cases"][0]["mode"] = mode
            records = self.records()
            records[0]["payload"]["manifest_sha256"] = canonical_hash(manifest)
            self.write(records)
            evidence, _ = import_event_trace(manifest, self.trace)
            self.assertEqual(assess(manifest, evidence)["cases"][0]["verdict"], "uncovered")

    def test_json_recursion_error_is_contract_error(self):
        # Valid nesting depths depend on the interpreter; force the actual
        # parser failure boundary rather than assuming one particular limit.
        with patch("rl_fault_proxy.contracts.json.loads", side_effect=RecursionError("nested input")):
            with self.assertRaisesRegex(ContractError, "nested input"):
                parse_json('{"x":[]}')


if __name__ == "__main__":
    unittest.main()
