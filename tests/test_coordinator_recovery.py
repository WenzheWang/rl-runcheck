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


if __name__ == "__main__":
    unittest.main()
