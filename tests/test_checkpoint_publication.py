import copy
import json
from pathlib import Path
import unittest

from rl_fault_proxy.checkpoint_publication import inspect
from rl_fault_proxy.contracts import ContractError


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/checkpoint-publication/receipt.json"


class CheckpointPublicationTests(unittest.TestCase):
    def setUp(self):
        self.packet = json.loads(EXAMPLE.read_text(encoding="utf-8"))

    def test_load_miss_and_repair(self):
        kind, boundary, _, rank, measured = inspect(self.packet, "blocked")
        self.assertEqual((kind, boundary, rank), ("failed_check", "worker_readback", 1))
        self.assertEqual(measured["blocked_generated_tokens"], 0)
        kind, boundary, _, _, measured = inspect(self.packet, "repaired")
        self.assertIsNone(kind)
        self.assertIsNone(boundary)
        self.assertEqual(measured["first_request_tokens"], 2)
        self.assertEqual(measured["sampled_worker_ranks"], 2)

    def test_earliest_manifest_mismatch(self):
        self.packet["publication"]["wire"]["1"]["manifest_sha256"] = "f" * 64
        self.packet["sample"]["repaired"]["0"]["digest"] = "0" * 64
        del self.packet["publication"]["wire"]["0"]
        kind, boundary, _, rank, _ = inspect(self.packet, "repaired")
        self.assertEqual((kind, boundary, rank), ("failed_check", "wire", 1))

    def test_first_request_needs_both_ranks(self):
        del self.packet["first"]["execution"]["1"]
        self.assertEqual(inspect(self.packet, "repaired")[:2], ("missing_evidence", "receipt"))

    def test_cannot_borrow_receipts(self):
        for scope, field, value in (
            (("checkpoint",), "step", 2),
            (("publication", "received", "1"), "rank", 0),
            (("first", "execution", "1"), "run_id", "different-run"),
            (("first", "execution", "1"), "scheduler_id", "other-request"),
            (("sample", "repaired", "1"), "pid", 999),
            (("control",), "prompt_sha256", "1" * 64),
        ):
            with self.subTest(scope=scope, field=field):
                packet = copy.deepcopy(self.packet)
                row = packet
                for key in scope:
                    row = row[key]
                row[field] = value
                with self.assertRaises(ContractError):
                    inspect(packet, "repaired")

    def test_repaired_result_cannot_hide_native_token_leak(self):
        self.packet["blocked"]["post_rejection_samples"][-1]["vllm:generation_tokens_total"] = 6
        result = inspect(self.packet, "repaired")
        self.assertEqual(result[:2], ("failed_check", "native_generation"))
        self.assertEqual(result[-1]["blocked_generated_tokens"], 1)

    def test_counter_windows_must_be_continuous(self):
        packet = copy.deepcopy(self.packet)
        packet["first"]["before"]["vllm:generation_tokens_total"] += 100
        packet["first"]["after"]["vllm:generation_tokens_total"] += 100
        with self.assertRaisesRegex(ContractError, "native rejection window"):
            inspect(packet, "repaired")

        packet = copy.deepcopy(self.packet)
        packet["control"]["before"]["vllm:generation_tokens_total"] += 100
        packet["control"]["after"]["vllm:generation_tokens_total"] += 100
        with self.assertRaisesRegex(ContractError, "continuous request sequence"):
            inspect(packet, "repaired")

    def test_native_first_result_detects_weight_and_logprob_mismatch(self):
        packet = copy.deepcopy(self.packet)
        packet["first"]["execution"]["1"]["digest"] = "0" * 64
        del packet["control"]
        self.assertEqual(inspect(packet, "repaired")[:2], ("failed_check", "first_request_weights"))
        packet = copy.deepcopy(self.packet)
        packet["control"]["logprobs"][0] = -0.2
        self.assertEqual(inspect(packet, "repaired")[:2], ("failed_check", "token_logprob"))

    def test_raw_stopped_attempt_preserves_blocked_evidence(self):
        import runpy
        from tempfile import TemporaryDirectory

        pack = runpy.run_path(str(EXAMPLE.with_name("pack.py")))["packet"]
        from rl_fault_proxy.contracts import canonical_hash

        with TemporaryDirectory() as temp:
            attempt = Path(temp)
            root = attempt / "update-capture"
            update = root / "update-00000001"
            update.mkdir(parents=True)
            run = self.packet["run_id"]
            scope = {"job_id": run, "step": 1}
            parameter = self.packet["sample"]["parameter"]
            checkpoint = self.packet["checkpoint"]
            weights = {"demo.projection.weight": {"shape": [1], "dtype": "torch.float32", "sha256": "a" * 64}}
            checkpoint.update(tensor_count=1, manifest_sha256=canonical_hash(weights))
            for phase in ("actor", "wire", "received"):
                for rank in (0, 1):
                    row = dict(scope, rank=rank, boundary=phase, weights=weights)
                    (update / f"full-{phase}-{rank}.json").write_text(json.dumps(row), encoding="utf-8")
            initial = [dict(scope, update_id=f"{run}:1", tp_rank=int(rank),
                            parameter=parameter, pid=row["pid"], digest=row["digest"])
                       for rank, row in self.packet["sample"]["initial"].items()]
            gate = dict(scope, update_id=f"{run}:1", parameter=parameter,
                        expected=self.packet["sample"]["expected"], initial_readback=initial,
                        blocked_request=self.packet["blocked"])
            gate_file = root / "full-checkpoint-gate.json"
            gate_file.write_text(json.dumps(gate), encoding="utf-8")
            receipt = pack(attempt, checkpoint)
            self.assertEqual(inspect(receipt, "blocked")[:2], ("failed_check", "worker_readback"))
            self.assertEqual(inspect(receipt, "repaired")[:2], ("missing_evidence", "receipt"))
            gate["first_request"] = self.packet["first"]
            gate_file.write_text(json.dumps(gate), encoding="utf-8")
            partial = pack(attempt, checkpoint)
            self.assertNotIn("completed_token_ids", partial["first"])
            self.assertNotIn("prompt_sha256", partial["first"])
            gate["blocked_request"]["update_id"] = "foreign:1"
            gate_file.write_text(json.dumps(gate), encoding="utf-8")
            with self.assertRaises(ContractError):
                pack(attempt, checkpoint)
