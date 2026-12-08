"""Focused checks for the opt-in, rank-local verl gradient observer."""

import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.verl_capture import capture_gradients

try:
    import torch
except (ImportError, OSError):
    torch = None


@unittest.skipIf(torch is None, "PyTorch is unavailable")
class VerlCaptureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.env = patch.dict(os.environ, {
            "RL_FAULT_PROXY_CAPTURE_DIR": str(self.directory),
            "RL_FAULT_PROXY_RUN_ID": "example-run",
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        self.engine = type("Engine", (), {})()
        self.engine.module = torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.Linear(1, 1))

    def rows(self):
        files = list(self.directory.glob("*.jsonl"))
        self.assertEqual(len(files), 1)
        return files[0], [json.loads(line) for line in files[0].read_text().splitlines()]

    def test_finite_nonfinite_missing_and_frozen_parameters(self):
        parameters = list(self.engine.module.parameters())
        parameters[-1].requires_grad_(False)
        parameters[0].grad = torch.tensor([[1.0, float("nan")]])
        parameters[1].grad = torch.tensor([float("inf")])
        original = parameters[0].grad.clone()
        first = capture_gradients(self.engine)
        self.assertEqual(first["seq"], 0)
        self.assertEqual(first["phase"], "unscaled_pre_clip")
        self.assertEqual(first["protocol"], "verl-gradient/v1")
        self.assertEqual(first["health"], {
            "tensor_count": 2, "element_count": 3,
            "missing_tensor_count": 1, "nonfinite_count": 2,
        })
        torch.testing.assert_close(parameters[0].grad, original, equal_nan=True)
        self.assertIsNone(parameters[-1].grad)
        parameters[0].grad = torch.zeros_like(parameters[0].grad)
        second = capture_gradients(self.engine)
        self.assertEqual(second["seq"], 1)
        self.assertEqual(second["health"]["nonfinite_count"], 1)
        path, rows = self.rows()
        self.assertEqual(rows, [first, second])
        self.assertIn(f"rank-{first['rank']}-pid-{os.getpid()}-", path.name)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_requires_opt_in_and_nonempty_selection(self):
        with patch.dict(os.environ, {"RL_FAULT_PROXY_RUN_ID": ""}):
            with self.assertRaises(ContractError):
                capture_gradients(self.engine)
        for parameter in self.engine.module.parameters():
            parameter.requires_grad_(False)
        with self.assertRaisesRegex(ContractError, "no trainable"):
            capture_gradients(self.engine)
        self.assertEqual(list(self.directory.glob("*.jsonl")), [])

    def test_configuration_drift_and_replaced_file_fail(self):
        capture_gradients(self.engine)
        with patch.dict(os.environ, {"RL_FAULT_PROXY_RUN_ID": "different"}):
            with self.assertRaises(ContractError):
                capture_gradients(self.engine)
        path, _ = self.rows()
        path.rename(path.with_suffix(".held"))
        path.write_text("replaced\n")
        with self.assertRaisesRegex(ContractError, "changed"):
            capture_gradients(self.engine)
        with self.assertRaisesRegex(ContractError, "poisoned"):
            capture_gradients(self.engine)
        self.assertEqual(path.read_text(), "replaced\n")

    def test_same_inode_truncation_poisoned_before_append(self):
        capture_gradients(self.engine)
        path, _ = self.rows()
        inode = path.stat().st_ino
        path.write_text("")
        self.assertEqual(path.stat().st_ino, inode)
        with self.assertRaisesRegex(ContractError, "changed"):
            capture_gradients(self.engine)
        with self.assertRaisesRegex(ContractError, "poisoned"):
            capture_gradients(self.engine)
        self.assertEqual(path.read_bytes(), b"")

    def test_short_write_poisoned_without_advancing_sequence(self):
        capture_gradients(self.engine)
        path, rows = self.rows()
        with patch("rl_fault_proxy.verl_capture.os.write", return_value=0):
            with self.assertRaisesRegex(OSError, "short gradient capture write"):
                capture_gradients(self.engine)
        self.assertEqual(self.engine._rl_fault_proxy_capture["seq"], 1)
        with self.assertRaisesRegex(ContractError, "poisoned"):
            capture_gradients(self.engine)
        self.assertEqual([json.loads(line) for line in path.read_text().splitlines()], rows)

    def test_thread_owner_rejection(self):
        capture_gradients(self.engine)
        errors = []
        worker = threading.Thread(target=lambda: errors.append(self._capture_error()))
        worker.start()
        worker.join()
        self.assertIsInstance(errors[0], ContractError)
        self.assertEqual(capture_gradients(self.engine)["seq"], 1)

    def _capture_error(self):
        try:
            capture_gradients(self.engine)
        except Exception as exc:
            return exc
        return None

    def test_no_distributed_collective_and_missing_gradient(self):
        with patch.object(torch.distributed, "is_initialized", return_value=False), \
             patch.object(torch.distributed, "get_rank", side_effect=AssertionError("rank lookup")), \
             patch.object(torch.distributed, "all_reduce", side_effect=AssertionError("collective")):
            record = capture_gradients(self.engine)
        self.assertEqual(record["rank"], 0)
        self.assertEqual(record["health"]["missing_tensor_count"], 4)
        self.assertEqual(record["health"]["element_count"], 0)


if __name__ == "__main__":
    unittest.main()
