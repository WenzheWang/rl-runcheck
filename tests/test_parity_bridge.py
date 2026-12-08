import copy
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from rl_fault_proxy.parity_bridge import import_parity, main


class ParityBridgeTests(unittest.TestCase):
    def setUp(self):
        position = {"trajectory": "synthetic-trajectory", "response_index": 1, "token_id": 42}
        actor_bits = struct.pack(">f", -0.5).hex()
        rollout_bits = struct.pack(">f", -0.25).hex()
        mismatch = {**position, "candidate_bits": actor_bits, "reference_bits": rollout_bits}
        fixture_rows_sha256 = hashlib.sha256(b"synthetic fixture rows").hexdigest()
        receipts = [
            {
                "step": step,
                "weight_sha256": hashlib.sha256(f"synthetic snapshot {step}".encode()).hexdigest(),
                "tensors": 2,
                "changed_tensors": step,
            }
            for step in range(3)
        ]
        epochs = [
            {
                **receipt,
                "comparison": {
                    "status": "MEASURED",
                    "native_mismatch_count": 0,
                    "native_comparable_tokens": 4,
                },
            }
            for receipt in receipts
        ]
        epochs[0]["comparison"].update(
            native_mismatch_count=1,
            first_native_mismatch=mismatch.copy(),
            trajectories=[{"first_native_mismatch": mismatch.copy()}],
        )
        self.canary = {
            "epochs": receipts,
            "canary": {
                "identity": {"model_id": "synthetic-model"},
                "fixture_rows_sha256": fixture_rows_sha256,
                "epochs": epochs,
            },
        }
        self.scorer = {
            **position,
            "fixture_rows_sha256": fixture_rows_sha256,
            "weight_sha256": receipts[0]["weight_sha256"],
            "actor_fp32_native": [-0.5, "f32", actor_bits],
            "rollout_native": [-0.25, "f32", rollout_bits],
            "actor_fp32_reproduced": True,
            "rollout_reproduced": True,
        }

    def test_fixture_links_position_but_model_binding_remains_unknown(self):
        result = import_parity(self.canary, self.scorer)
        self.assertEqual(result["position_link"], "matched")
        self.assertEqual(result["model_link"], "unknown")
        self.assertEqual(result["status"], "unknown")
        self.assertEqual([r["native_mismatch_count"] for r in result["rounds"]], [1, 0, 0])
        self.assertEqual(result["scorer_position"]["token_id"], 42)
        self.assertTrue(result["checks"]["three_weight_receipts"])

    def test_mutated_snapshot_or_bits_disables_link(self):
        altered = copy.deepcopy(self.scorer)
        altered["weight_sha256"] = hashlib.sha256(b"different synthetic snapshot").hexdigest()
        self.assertEqual(import_parity(self.canary, altered)["position_link"], "unknown")
        altered = copy.deepcopy(self.scorer)
        altered["actor_fp32_native"][-1] = "00000000"
        self.assertEqual(import_parity(self.canary, altered)["position_link"], "unknown")

    def test_direct_model_binding_when_supplied(self):
        scorer = copy.deepcopy(self.scorer)
        scorer["model_id"] = self.canary["canary"]["identity"]["model_id"]
        result = import_parity(self.canary, scorer)
        self.assertEqual(result["status"], "linked")
        scorer["model_id"] = "other"
        self.assertEqual(import_parity(self.canary, scorer)["status"], "unknown")

    def test_empty_bits_and_missing_fields_cannot_match(self):
        scorer = copy.deepcopy(self.scorer)
        scorer["actor_fp32_native"] = []
        self.assertEqual(import_parity(self.canary, scorer)["position_link"], "unknown")
        scorer = copy.deepcopy(self.scorer)
        scorer.pop("trajectory")
        self.assertFalse(import_parity(self.canary, scorer)["checks"]["first_location_match"])
        scorer = copy.deepcopy(self.scorer)
        scorer.pop("token_id")
        canary = copy.deepcopy(self.canary)
        canary["canary"]["epochs"][0]["comparison"]["trajectories"][0]["first_native_mismatch"].pop("token_id")
        self.assertFalse(import_parity(canary, scorer)["checks"]["target_token_match"])
        canary = copy.deepcopy(self.canary)
        canary["epochs"].append(copy.deepcopy(canary["epochs"][0]))
        self.assertFalse(import_parity(canary, self.scorer)["checks"]["three_weight_receipts"])
        canary = copy.deepcopy(self.canary)
        canary["epochs"][0].pop("tensors")
        canary["canary"]["epochs"][0].pop("tensors")
        self.assertFalse(import_parity(canary, self.scorer)["checks"]["three_weight_receipts"])

    def test_cli_distinguishes_archived_and_current_script_hash(self):
        archived_audit = b"# archived synthetic audit script\n"
        current_audit = b"# revised synthetic audit script\n"
        archived_digest = hashlib.sha256(archived_audit).hexdigest()
        current_digest = hashlib.sha256(current_audit).hexdigest()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            canary_path = directory / "canary.json"
            canary_path.write_text(json.dumps(self.canary))
            scorer_path = directory / "scorer.json"
            scorer_path.write_text(json.dumps(self.scorer))
            (directory / "INPUTS.sha256").write_text(f"{archived_digest}  audit.py\n")
            current_path = directory / "audit.py"
            current_path.write_bytes(current_audit)

            argv = ["parity_bridge", str(canary_path), str(scorer_path)]
            output = StringIO()
            with patch("sys.argv", argv), redirect_stdout(output):
                main()
            tool = json.loads(output.getvalue())["tool"]
            self.assertEqual(tool["archived_audit_sha256"], archived_digest)
            self.assertNotIn("current_audit_sha256", tool)
            self.assertIsNone(tool["current_matches_archive"])

            output = StringIO()
            with patch("sys.argv", [*argv, "--audit-source", str(current_path)]), redirect_stdout(output):
                main()
            tool = json.loads(output.getvalue())["tool"]
            self.assertEqual(tool["archived_audit_sha256"], archived_digest)
            self.assertEqual(tool["current_audit_sha256"], current_digest)
            self.assertFalse(tool["current_matches_archive"])


if __name__ == "__main__":
    unittest.main()
