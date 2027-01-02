"""Four controlled CPU comparisons for the GRPO roster companion."""

import unittest

from rl_fault_proxy.grpo_worker_generation import (
    audit_worker_readbacks,
    freeze_publisher_roster,
)

BINDING = {
    "candidate_id": "a" * 64,
    "change_digest": "b" * 64,
    "attempt": "c" * 64,
    "update": 0,
}
WEIGHTS = {0: "d" * 64, 1: "e" * 64}


def publisher_snapshot(second="current-rank-1"):
    return freeze_publisher_roster(
        "cpu-example", BINDING, WEIGHTS,
        [{"rank": 0, "incarnation": "current-rank-0"}, {"rank": 1, "incarnation": second}],
    )


def readback(rank, worker):
    return {
        "runcheck_binding": dict(BINDING),
        "tp_rank": rank,
        "worker_incarnation": worker,
        "digest": WEIGHTS[rank],
    }


class WorkerGenerationTest(unittest.TestCase):
    def test_stale_worker_with_equal_weights_is_rejected(self):
        result = audit_worker_readbacks(
            publisher_snapshot(), [readback(0, "current-rank-0"), readback(1, "old-rank-1")]
        )
        self.assertEqual(result["verdict"], "failed_check")
        self.assertEqual(
            result["roster_audit"]["first"]["wrong_worker"], {"replica": 0, "tp_rank": 1}
        )
        self.assertEqual(result["roster_audit"]["counts"]["stale"], 0)

    def test_missing_worker_identity_is_incomplete(self):
        with self.subTest(source="worker"):
            result = audit_worker_readbacks(
                publisher_snapshot(), [readback(0, "current-rank-0"), readback(1, None)]
            )
            self.assertEqual(result["verdict"], "missing_evidence")
            self.assertEqual(
                result["roster_audit"]["first"]["missing"], {"replica": 0, "tp_rank": 1}
            )
        with self.subTest(source="publisher"):
            result = audit_worker_readbacks(
                publisher_snapshot(None),
                [readback(0, "current-rank-0"), readback(1, "current-rank-1")],
            )
            self.assertEqual(result["verdict"], "missing_evidence")
            self.assertEqual(result["missing_publisher_ranks"], [1])

    def test_current_worker_is_verified_only_in_shadow(self):
        snapshot = publisher_snapshot()
        result = audit_worker_readbacks(
            snapshot, [readback(0, "current-rank-0"), readback(1, "current-rank-1")]
        )
        self.assertEqual(result["scope"]["update"], 1)
        self.assertEqual(result["binding"]["update"], 0)
        self.assertEqual(result["verdict"], "verified")
        self.assertFalse(result["authorizes_promotion"])

    def test_conflict_wins_and_other_missing_slot_is_retained(self):
        result = audit_worker_readbacks(
            publisher_snapshot(), [readback(0, "old-rank-0"), readback(1, None)]
        )
        self.assertEqual(result["verdict"], "failed_check")
        self.assertEqual(
            result["roster_audit"]["first"],
            {"wrong_worker": {"replica": 0, "tp_rank": 0}, "missing": {"replica": 0, "tp_rank": 1}},
        )
        self.assertFalse(result["authorizes_promotion"])

        for publisher, worker in (("current-rank-1", None), (None, "current-rank-1")):
            with self.subTest(publisher=publisher, worker=worker):
                observation = {**readback(1, worker), "digest": "f" * 64}
                result = audit_worker_readbacks(
                    publisher_snapshot(publisher), [readback(0, "current-rank-0"), observation]
                )
                self.assertEqual(result["verdict"], "failed_check")
                self.assertEqual(result["conflicts_without_worker_identity"]["stale"], [1])
                if publisher is None:
                    self.assertEqual(result["missing_publisher_ranks"], [1])
                else:
                    self.assertEqual(result["roster_audit"]["counts"]["missing"], 1)
