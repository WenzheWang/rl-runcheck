import copy
import contextlib
import hashlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from rl_fault_proxy.contracts import ContractError, canonical_hash
from rl_fault_proxy.cli import main
from rl_fault_proxy.coordinator_recovery import SCHEMA, audit
from rl_fault_proxy.diagnostic_evidence import publication_roster_evidence


FIXTURE = Path(__file__).resolve().parents[1] / "examples/publication-roster/coordinator-recovery.json"
NATIVE_FIXTURE = FIXTURE.with_name("coordinator-native-grpo.json")


def receipt():
    roster = []
    for replica in range(2):
        for tp_rank in range(2):
            roster.append({"replica": replica, "tp_rank": tp_rank,
                           "worker": f"worker-{replica}-{tp_rank}",
                           "sha256": hashlib.sha256(f"{replica}/{tp_rank}".encode()).hexdigest()})
    prior = {"run": "run-a", "attempt": "attempt-a", "update": 4, "publication": "publish-4"}
    recovered = {"run": "run-a", "attempt": "attempt-a", "update": 5, "publication": "publish-5"}
    def readbacks(scope):
        return [dict(row, scope=copy.deepcopy(scope)) for row in roster]
    stale = {"missing": 4, "duplicate": 0, "unexpected": 0, "foreign": 4,
             "wrong_worker": 0, "stale": 0}
    stale_report = {"verdict": "failed_check", "counts": stale,
                    "first": {"foreign": {"replica": 0, "tp_rank": 0},
                              "missing": {"replica": 0, "tp_rank": 0}},
                    "expected_slots": 4, "observed_slots": 4}
    fresh_report = {"verdict": "verified", "counts": dict.fromkeys(stale, 0), "first": {},
                    "expected_slots": 4, "observed_slots": 4}
    projection_rows = lambda counts: [{"replica": row["replica"], "tp_rank": row["tp_rank"],
                                       "worker": row["worker"], "completed": count}
                                      for row, count in zip(roster, counts)]
    manifest_sha256 = canonical_hash({"scope": recovered, "roster": roster})
    return {"schema": SCHEMA, "topology": {"device": "a800", "nodes": 2, "replicas": 2, "tp": 2},
            "roster": roster, "prior": {"scope": prior, "readbacks": readbacks(prior)},
            "recovered": {"scope": recovered, "readbacks": readbacks(recovered)},
            "commit": {"previous_instance": "coordinator-a", "reopened_instance": "coordinator-b",
                       "previous_revision": 9, "reopened_revision": 9, "reaped": True, "reopen_ms": 12.5,
                       "sequence": 3, "manifest_sha256": manifest_sha256},
            "observed": {"stale_report": stale_report, "fresh_report": fresh_report,
                         "verifications": {"stale": {"instance": "coordinator-b", "revision": 9, "sequence": 1},
                                           "fresh": {"instance": "coordinator-b", "revision": 9, "sequence": 2}},
                         "device_projection_counts": {"before_crash": projection_rows([3, 3, 3, 3]),
                                                      "after_stale_rejection": projection_rows([3, 3, 3, 3]),
                                                      "after_fresh_readback": projection_rows([4, 4, 4, 4])}}}


class CoordinatorRecoveryTests(unittest.TestCase):
    def test_archived_fixture_and_ci_diagnose_are_complete(self):
        archived = json.loads(FIXTURE.read_text())
        self.assertEqual(audit(archived)["status"], "verified")
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(["diagnose", "--exit-policy", "ci", "publication-roster", str(FIXTURE)])
        self.assertEqual(code, 0, stderr.getvalue())
        self.assertEqual(json.loads(stdout.getvalue())["check_status"], "worker_observed")

    def test_complete_recovery_is_verified_and_separates_projections_from_tokens(self):
        result = audit(receipt())
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["fresh_report"]["verdict"], "verified")
        self.assertEqual(result["archived_summary"]["completed_device_projections"], {
            "before_crash": 12, "after_stale_rejection": 12, "after_fresh_readback": 16})
        self.assertEqual(result["archived_summary"]["fresh_projection_delta"], 4)
        self.assertEqual(result["archived_summary"]["rl_tokens"], "not_measured")

    def test_diagnose_maps_a_complete_sequence_to_worker_observed(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "receipt.json"
            path.write_text(json.dumps(receipt()))
            result = publication_roster_evidence(path)
        self.assertEqual(result["check_status"], "worker_observed")
        self.assertEqual(result["last_verified_stage"], "publication_readback")

    def test_contradictions_are_contract_errors(self):
        mutations = (
            lambda value: value["recovered"]["scope"].update(update=4),
            lambda value: value["recovered"]["scope"].update(publication="publish-4"),
            lambda value: value["commit"].update(reopened_instance="coordinator-a"),
            lambda value: value["commit"].update(reopened_revision=10),
            lambda value: value["commit"].update(reopen_ms=math.inf),
            lambda value: value["commit"].update(manifest_sha256="0" * 64),
            lambda value: value["observed"]["verifications"]["stale"].update(sequence=2),
            lambda value: value["recovered"]["readbacks"][0].update(worker="retired"),
            lambda value: value["recovered"]["readbacks"][0].update(sha256="0" * 64),
            lambda value: value["recovered"]["readbacks"].__setitem__(
                1, copy.deepcopy(value["recovered"]["readbacks"][0])),
            lambda value: value["observed"]["verifications"]["fresh"].update(instance="coordinator-c"),
            lambda value: value["observed"]["device_projection_counts"]["after_stale_rejection"][3].update(completed=4),
            lambda value: value["observed"].update(fresh_report={}),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                value = receipt()
                mutate(value)
                with self.assertRaises(ContractError):
                    audit(value)

    def test_boolean_projection_count_is_not_an_integer(self):
        value = receipt()
        value["observed"]["device_projection_counts"]["before_crash"][0]["completed"] = True
        with self.assertRaisesRegex(ContractError, "nonnegative integer"):
            audit(value)

    def test_projection_slots_are_bound_to_the_declared_worker_and_unique(self):
        for mutate in (
            lambda value: value["observed"]["device_projection_counts"]["before_crash"].__setitem__(
                1, copy.deepcopy(value["observed"]["device_projection_counts"]["before_crash"][0])),
            lambda value: value["observed"]["device_projection_counts"]["before_crash"][0].update(worker="other"),
        ):
            with self.subTest(mutate=mutate):
                value = receipt()
                mutate(value)
                with self.assertRaises(ContractError):
                    audit(value)


class CoordinatorNativeGRPOTests(unittest.TestCase):
    def run_receipt(self, path, *, format="json"):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(["diagnose", "--exit-policy", "ci", "--format", format,
                         "publication-roster", str(path)])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_ascend_replica_scale_archive(self):
        fixture = FIXTURE.with_name("ascend-replica-scale.json")
        code, output, error = self.run_receipt(fixture)
        self.assertEqual((code, error), (0, ""))
        report = json.loads(output)
        self.assertEqual(report["last_verified_stage"], "device_time")
        self.assertEqual(report["source_sha256"]["receipt"], hashlib.sha256(fixture.read_bytes()).hexdigest())
        self.assertEqual([arm["cards"] for arm in report["ascend_replica_scale"]["arms"]], [4, 8])
        code, output, error = self.run_receipt(fixture, format="text")
        self.assertEqual((code, error), (0, ""))
        self.assertIn("4 replicas (8 cards): zero tokens generated or delivered", output)
        self.assertIn("reserved card-hours", output)

    def test_ascend_replica_scale_rejects_leaks_missing_ranks_and_impossible_accounting(self):
        fixture = FIXTURE.with_name("ascend-replica-scale.json")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "comparison.json"
            for change, expected_exit, stage in (
                ("leak", 10, "stale_weight_hold"),
                ("incomplete", 20, "recovered_replica_requests"),
                ("totals", 10, "device_time"),
                ("unreserved", 10, "device_time"),
            ):
                with self.subTest(change=change):
                    archive = json.loads(fixture.read_bytes())
                    arm = archive["arms"][1]
                    accounting = archive["accounting"]
                    if change == "leak":
                        arm["stale"]["requests"][3]["generated_tokens"] = 1
                    elif change == "incomplete":
                        arm["repaired"]["readbacks"].pop()
                    elif change == "totals":
                        accounting["container_card_nanoseconds"] += 1
                    else:
                        elapsed = accounting["reserved"]["elapsed_ns"]
                        accounting["reserved"]["elapsed_ns"] = 1
                        accounting["reservation_card_nanoseconds"] -= 8 * (elapsed - 1)
                    path.write_text(json.dumps(archive), encoding="utf-8")
                    code, output, error = self.run_receipt(path)
                    self.assertEqual((code, error), (expected_exit, ""))
                    self.assertEqual(json.loads(output)["observed_boundary"]["stage"], stage)

    def test_native_summary_report_uses_actual_observations(self):
        code, stdout, stderr = self.run_receipt(NATIVE_FIXTURE)
        self.assertEqual(code, 0, stderr)
        report = json.loads(stdout)
        self.assertEqual(report["evidence_mode"], "native_summary")
        self.assertEqual(report["last_verified_stage"], "worker_loss")
        self.assertEqual(report["source_sha256"]["receipt"], hashlib.sha256(NATIVE_FIXTURE.read_bytes()).hexdigest())
        summary = report["coordinator_grpo_recovery"]
        self.assertEqual((summary["generated_tokens_while_held"], summary["delivered_tokens_while_held"],
                          summary["first_reply_policy"], summary["first_reply_tokens"],
                          summary["first_reply_actor_loss_matches"]), (0, 0, 1, 161, 1))
        self.assertIs(summary["rollout_logprobs_checked"], False)
        code, text, stderr = self.run_receipt(NATIVE_FIXTURE, format="text")
        self.assertEqual(code, 0, stderr)
        self.assertIn("Paused engine-generated tokens: 0", text)
        self.assertIn("First admitted request matches in actor loss inputs: 1", text)

    def test_first_failed_check_and_missing_evidence_are_distinct(self):
        archived = json.loads(NATIVE_FIXTURE.read_bytes())
        cases = (
            ({"stale_ranks": 1}, 10, "prior_readback_rejection", None),
            ({"generated_tokens_while_held": 1, "delivered_tokens_while_held": None},
             10, "paused_rollout", "prior_readback_rejection"),
            ({"delivered_tokens_while_held": None}, 20, "paused_rollout", "prior_readback_rejection"),
            ({"first_reply_policy": 0, "first_reply_actor_loss_matches": 0},
             10, "first_request_after_resume", "paused_rollout"),
            ({"policy_after": 2, "first_reply_policy": 2}, 10, "first_request_after_resume", "paused_rollout"),
            ({"first_reply_actor_loss_matches": 2}, 10, "worker_loss", "first_request_after_resume"),
            ({"first_reply_actor_loss_matches": None}, 20, "worker_loss", "first_request_after_resume"),
            ({"first_reply_digest_unique": False}, 20, "worker_loss", "first_request_after_resume"),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "native.json"
            for changes, expected, stage, last in cases:
                with self.subTest(changes=changes):
                    path.write_text(json.dumps(dict(archived, **changes)))
                    code, stdout, stderr = self.run_receipt(path)
                    self.assertEqual(code, expected, stderr)
                    report = json.loads(stdout)
                    self.assertEqual(report["observed_boundary"]["stage"], stage)
                    self.assertEqual(report["last_verified_stage"], last)
                    self.assertEqual(report["next_action"]["kind"],
                                     "inspect_failed_check" if expected == 10 else "collect_stage_evidence")

    def test_sampled_native_apply_omission_and_evidence_gaps(self):
        fixture = FIXTURE.with_name("a800-grpo-apply-omission.json")
        archived = json.loads(fixture.read_bytes())
        code, stdout, stderr = self.run_receipt(fixture)
        self.assertEqual(code, 0, stderr)
        report = json.loads(stdout)
        self.assertEqual(report["last_verified_stage"], "worker_loss")
        result = report["grpo_apply_omission"]
        self.assertEqual(result["blocked"], {
            "stale": {"generated_tokens": 0, "delivered_tokens": 0},
            "missing": {"generated_tokens": 0, "delivered_tokens": 0},
        })
        self.assertEqual((result["repaired_tp_ranks"], result["first_reply_policy"],
                          result["first_reply_tokens"], result["actor_loss_matches"]), ([0, 1], 1, 155, 1))
        self.assertIs(result["skipped_shard_matched_prior_policy"], False)
        self.assertIs(result["rollout_logprobs_checked"], False)
        _, text, _ = self.run_receipt(fixture, format="text")
        self.assertIn("Missing readback: 0 generated, 0 delivered", text)

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "omission.json"
            for value, expected in ((True, 10), (None, 20)):
                with self.subTest(matches_publisher=value):
                    changed = dict(archived, skipped_shard_matches_current_publisher=value)
                    path.write_text(json.dumps(changed))
                    code, stdout, stderr = self.run_receipt(path)
                    self.assertEqual(code, expected, stderr)
                    self.assertEqual(json.loads(stdout)["observed_boundary"]["stage"], "native_apply_omission")
            for arm, count, expected, stage in (
                ("stale", 1, 10, "stale_weight_rejection"),
                ("missing", None, 20, "missing_readback_rejection"),
            ):
                with self.subTest(arm=arm):
                    changed = copy.deepcopy(archived)
                    changed["blocked"][arm]["generated_tokens"] = count
                    path.write_text(json.dumps(changed))
                    code, stdout, stderr = self.run_receipt(path)
                    self.assertEqual(code, expected, stderr)
                    self.assertEqual(json.loads(stdout)["observed_boundary"]["stage"], stage)
                    self.assertEqual(json.loads(stdout)["observed_boundary"]["rank"], 1)

    def test_four_card_replay_reports_two_first_replies_and_detects_gaps(self):
        fixture = FIXTURE.with_name("a800-grpo-two-replica.json")
        report_code, stdout, stderr = self.run_receipt(fixture)
        self.assertEqual(report_code, 0, stderr)
        report = json.loads(stdout)
        self.assertEqual(report["last_verified_stage"], "worker_loss")
        summary = report["grpo_replica_gate"]
        self.assertEqual(summary["topology"], {"device": "a800", "cards": 4, "nodes": 2, "replicas": 2, "tp": 2})
        self.assertEqual(summary["first_replies"], [
            {"replica": 0, "policy": 1, "tokens": 170, "actual_loss_matches": 1},
            {"replica": 1, "policy": 1, "tokens": 116, "actual_loss_matches": 1},
        ])
        _, text, _ = self.run_receipt(fixture, format="text")
        self.assertIn("Stale active weight: generated [0, 0], delivered [0, 0]", text)
        self.assertIn("Replica 1: policy 1, 116 reply tokens", text)
        archive = json.loads(fixture.read_bytes())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "two-replica.json"
            for field, count, expected, stage in (
                ("stale", 1, 10, "stale_weight_rejection"),
                ("missing", None, 20, "missing_readback_rejection"),
            ):
                with self.subTest(field=field):
                    changed = copy.deepcopy(archive)
                    changed[field]["generated_by_replica"][1] = count
                    path.write_text(json.dumps(changed))
                    code, stdout, stderr = self.run_receipt(path)
                    self.assertEqual(code, expected, stderr)
                    self.assertEqual(json.loads(stdout)["observed_boundary"]["stage"], stage)
            replies = archive["first_replies"]
            for replica_replies, expected, stage in (
                (replies[:1], 20, "first_request_after_resume"),
                ([replies[0], dict(replies[1], policy=0)], 10, "first_request_after_resume"),
                ([replies[0], dict(replies[1], actual_loss_matches=2)], 10, "worker_loss"),
            ):
                with self.subTest(stage=stage, expected=expected):
                    path.write_text(json.dumps(dict(archive, first_replies=replica_replies)))
                    code, stdout, stderr = self.run_receipt(path)
                    self.assertEqual(code, expected, stderr)
                    self.assertEqual(json.loads(stdout)["observed_boundary"]["stage"], stage)

    def test_boolean_token_count_is_invalid_input(self):
        archived = json.loads(NATIVE_FIXTURE.read_bytes())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "native.json"
            path.write_text(json.dumps(dict(archived, generated_tokens_while_held=False)))
            code, stdout, stderr = self.run_receipt(path)
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("generated_tokens_while_held", stderr)


if __name__ == "__main__":
    unittest.main()
