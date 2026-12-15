import json
from pathlib import Path
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.diagnostic_evidence import nccl_publication_evidence
from rl_fault_proxy.nccl_publication import inspect


RECEIPT = Path(__file__).resolve().parents[1] / "examples/nccl-publication/receipt.json"


class NcclPublicationTests(unittest.TestCase):
    def setUp(self):
        self.trace = json.loads(RECEIPT.read_text(encoding="utf-8"))

    def test_saved_epochs_through_diagnostic(self):
        for epoch, status, stage in ((1, "blocked", "pause"),
                                     (2, "blocked", "cuda_ipc"),
                                     (3, "worker_observed", None)):
            with self.subTest(epoch=epoch):
                result = nccl_publication_evidence(RECEIPT, epoch)
                self.assertEqual(result["check_status"], status)
                self.assertEqual((result["observed_boundary"] or {}).get("stage"), stage)
                self.assertEqual(result["epoch"], epoch)

    def test_first_native_boundary(self):
        replica = self.trace["epochs"]["3"]["receivers"]["0"]
        replica["active"]["sha256"] = "1" * 64
        self.assertEqual(inspect(self.trace, 3)[:2], ("failed_check", "worker_readback"))
        replica["ipc"]["sha256"] = "2" * 64
        self.assertEqual(inspect(self.trace, 3)[:2], ("failed_check", "cuda_ipc"))
        replica["wire"]["sha256"] = "3" * 64
        self.assertEqual(inspect(self.trace, 3)[:2], ("failed_check", "nccl_receive"))

    def test_readback_absence_is_evidence_gap(self):
        del self.trace["epochs"]["3"]["receivers"]["1"]["active"]
        self.assertEqual(inspect(self.trace, 3)[:2], ("missing_evidence", "receipt"))

    def test_same_replica_cross_epoch_is_invalid(self):
        rounds = self.trace["epochs"]
        rounds["3"]["receivers"]["0"] = rounds["2"]["receivers"]["0"]
        with self.assertRaisesRegex(ContractError, "different run, epoch, or worker"):
            inspect(self.trace, 3)

    def test_request_counters_cannot_use_other_worker(self):
        request = self.trace["epochs"]["3"]["receivers"]["0"]["first_request"]
        request["worker"] = self.trace["workers"]["1"]
        with self.assertRaisesRegex(ContractError, "different run, epoch, or worker"):
            inspect(self.trace, 3)

    def test_native_leak_with_missing_token_observation(self):
        probe, = self.trace["epochs"]["2"]["blocked_probes"]
        probe["after"]["submissions"] += 1
        del probe["after"]["tokens"]
        del probe["after"]["labels"]
        del probe["lease_epoch"]
        self.assertEqual(inspect(self.trace, 2)[:2], ("failed_check", "native_generation"))

    def test_earliest_stage_is_chosen_across_replicas(self):
        replicas = self.trace["epochs"]["3"]["receivers"]
        replicas["0"]["active"]["sha256"] = "1" * 64
        replicas["1"]["wire"]["sha256"] = "2" * 64
        result = inspect(self.trace, 3)
        self.assertEqual(result[:2], ("failed_check", "nccl_receive"))
        self.assertEqual(result[3], "1")

    def test_incomplete_probe_does_not_hide_other_receiver_leak(self):
        probes = self.trace["epochs"]["3"]["blocked_probes"]
        first, = probes
        del first["after"]["labels"]
        second = dict(first, replica="1", worker=self.trace["workers"]["1"],
                      after={"submissions": 1})
        probes.append(second)
        result = inspect(self.trace, 3)
        self.assertEqual(result[:2], ("failed_check", "native_generation"))
        self.assertEqual(result[3], "1")

    def test_packed_record_cannot_be_copied_from_previous_epoch(self):
        rounds = self.trace["epochs"]
        rounds["3"]["receivers"]["1"]["ipc"] = rounds["2"]["receivers"]["0"]["ipc"]
        with self.assertRaisesRegex(ContractError, "different run, epoch, or worker"):
            inspect(self.trace, 3)
