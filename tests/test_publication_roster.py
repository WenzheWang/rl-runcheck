import copy
import hashlib
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.publication_roster import SCHEMA, audit


SCOPE = {"run": "run-42", "attempt": "attempt-a", "update": 7, "publication": "actor"}


def roster(size):
    rows = []
    for replica in range(size):
        worker = f"worker-{replica:05d}"
        rows.append({"replica": replica, "tp_rank": 0, "worker": worker,
                     "sha256": hashlib.sha256(str(replica).encode()).hexdigest()})
    return rows


def receipt(size=2):
    rows = roster(size)
    return {"schema": SCHEMA, "scope": copy.deepcopy(SCOPE), "roster": rows,
            "readbacks": [dict(row, scope=copy.deepcopy(SCOPE)) for row in rows]}


class PublicationRosterTests(unittest.TestCase):
    def test_verified_complete_roster(self):
        report = audit(receipt())
        self.assertEqual(report["verdict"], "verified")
        self.assertEqual(report["counts"], dict.fromkeys(
            ("missing", "duplicate", "unexpected", "foreign", "wrong_worker", "stale"), 0))
        self.assertEqual(report["first"], {})
        self.assertEqual((report["expected_slots"], report["observed_slots"]), (2, 2))

    def test_duplicate_cross_scope_missing_wrong_worker_and_stale_are_reported(self):
        packet = receipt(3)
        packet["readbacks"] = [
            packet["readbacks"][0],
            copy.deepcopy(packet["readbacks"][0]),
            dict(packet["readbacks"][1], worker="reused-worker", sha256="0" * 64),
            {"replica": 99, "tp_rank": 0, "worker": "other", "sha256": "1" * 64,
             "scope": dict(SCOPE, update=8)},
            {"replica": 98, "tp_rank": 0, "worker": "other", "sha256": "2" * 64,
             "scope": copy.deepcopy(SCOPE)},
        ]
        report = audit(packet)
        self.assertEqual(report["verdict"], "failed_check")
        self.assertEqual(report["counts"], {
            "missing": 1, "duplicate": 1, "unexpected": 1, "foreign": 1,
            "wrong_worker": 1, "stale": 1,
        })
        self.assertEqual(report["first"], {
            "duplicate": {"replica": 0, "tp_rank": 0},
            "wrong_worker": {"replica": 1, "tp_rank": 0},
            "stale": {"replica": 1, "tp_rank": 0},
            "foreign": {"replica": 99, "tp_rank": 0},
            "unexpected": {"replica": 98, "tp_rank": 0},
            "missing": {"replica": 2, "tp_rank": 0},
        })

    def test_cross_update_and_cross_attempt_are_foreign(self):
        for key, value in (("update", 8), ("attempt", "attempt-b")):
            with self.subTest(key=key):
                packet = receipt(1)
                packet["readbacks"][0]["scope"][key] = value
                report = audit(packet)
                self.assertEqual(report["verdict"], "failed_check")
                self.assertEqual(report["counts"]["foreign"], 1)
                self.assertEqual(report["counts"]["missing"], 1)

    def test_empty_readbacks_are_missing_evidence(self):
        packet = receipt(1)
        packet["readbacks"] = []
        self.assertEqual(audit(packet)["verdict"], "missing_evidence")
        packet = receipt(2)
        packet["readbacks"].pop()
        self.assertEqual(audit(packet)["verdict"], "missing_evidence")

    def test_roster_identity_and_publisher_digest_are_strict(self):
        packet = receipt(2)
        packet["roster"][1]["worker"] = packet["roster"][0]["worker"]
        with self.assertRaisesRegex(ContractError, "duplicate worker identity"):
            audit(packet)
        packet = receipt(1)
        packet["roster"][0]["sha256"] = "f" * 64
        self.assertEqual(audit(packet)["counts"]["stale"], 1)

    def test_targeted_readback_replaces_only_the_retired_worker_receipt(self):
        packet = receipt(4)
        for group in (packet["roster"], packet["readbacks"]):
            for index, row in enumerate(group):
                row["replica"], row["tp_rank"] = divmod(index, 2)
                row["worker"] = f"host-a:{100 + index}:840"
        active = copy.deepcopy(packet["readbacks"][3])
        packet["readbacks"][3]["worker"] = "host-a:103:810"

        rejected = audit(packet)
        self.assertEqual(rejected["verdict"], "failed_check")
        self.assertEqual(rejected["first"], {"wrong_worker": {"replica": 1, "tp_rank": 1}})
        self.assertEqual(rejected["counts"]["stale"], 0)

        missing = copy.deepcopy(packet)
        missing["readbacks"].pop()
        self.assertEqual(audit(missing)["verdict"], "missing_evidence")
        duplicated = copy.deepcopy(packet)
        duplicated["readbacks"].append(active)
        duplicate_report = audit(duplicated)
        self.assertEqual(duplicate_report["verdict"], "failed_check")
        self.assertEqual(duplicate_report["counts"]["duplicate"], 1)

        packet["readbacks"][3] = active
        self.assertEqual(audit(packet)["verdict"], "verified")
        packet["readbacks"][2]["scope"]["attempt"] = "retired-attempt"
        reused = audit(packet)
        self.assertEqual(reused["verdict"], "failed_check")
        self.assertEqual(reused["first"]["foreign"], {"replica": 1, "tp_rank": 0})

    def test_startup_prewarm_cannot_supply_an_active_rank_readback(self):
        packet = receipt(4)
        for group in (packet["roster"], packet["readbacks"]):
            for index, row in enumerate(group):
                row["replica"], row["tp_rank"] = divmod(index, 2)
        current = packet["readbacks"][3]
        synthetic = dict(current, scope=dict(current["scope"], run="run-42-prewarm", attempt="attempt-a-prewarm"))
        packet["readbacks"][3] = synthetic
        rejected = audit(packet)
        self.assertEqual(rejected["verdict"], "failed_check")
        failed_slot = {"replica": 1, "tp_rank": 1}
        self.assertEqual(rejected["first"], {"foreign": failed_slot, "missing": failed_slot})

        packet["readbacks"][3] = current
        self.assertEqual(audit(packet)["verdict"], "verified")

    def test_large_synthetic_rosters_have_bounded_reports(self):
        for size in (1_024, 16_384):
            with self.subTest(size=size):
                packet = receipt(size)
                for group in (packet["roster"], packet["readbacks"]):
                    for slot, row in enumerate(group):
                        row["replica"], row["tp_rank"] = divmod(slot, 8)
                report = audit(packet)
                self.assertEqual(report["verdict"], "verified")
                self.assertEqual(report["expected_slots"], size)
                self.assertEqual(report["observed_slots"], size)
                self.assertEqual(report["first"], {})
                packet["readbacks"][-1]["scope"]["attempt"] = "previous-attempt"
                rejected = audit(packet)
                self.assertEqual(rejected["verdict"], "failed_check")
                self.assertEqual(rejected["counts"]["foreign"], 1)
                self.assertEqual(rejected["first"]["foreign"], {"replica": size // 8 - 1, "tp_rank": 7})


if __name__ == "__main__":
    unittest.main()
