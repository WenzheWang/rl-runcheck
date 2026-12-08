import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.demo_events import create_demo
from rl_fault_proxy.event_contracts import make_header
from rl_fault_proxy.event_writer import EventWriter


def header(root):
    paths = create_demo(root / "fixture")
    manifest = json.loads(paths["manifest"].read_text())
    return make_header(manifest, mode="S", origin="synthetic", expected_train_ranks=[0, 1],
                       expected_rollout_workers=["rollout-0"], initial_policy_version="p0",
                       initial_optimizer_step=0, initial_state_id="synthetic-state-0",
                       producer_revision="test", algorithm_id="synthetic-grpo",
                       reward_id="synthetic-rule-v1", sampling_id="synthetic-v1", mapping_valid=True)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class EventWriterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_snapshot_validation_partial_close_and_no_overwrite(self):
        h = header(self.root)
        p = self.root / "trace.jsonl"
        times = iter([10, 11, 12])
        writer = EventWriter(p, h, clock=lambda: next(times))
        h["expected_train_ranks"].append(9)
        with self.assertRaises(ContractError):
            writer.emit("rollout", {"bad": 1})
        payload = {"iteration": 0, "rollout_id": "r", "policy_version": "p0",
                   "generated_tokens": 8, "sample_count": 2}
        writer.emit("rollout", payload)
        payload["policy_version"] = "changed"
        writer.close()
        writer.close()
        self.assertEqual([r["seq"] for r in rows(p)], [0, 1])
        self.assertEqual(rows(p)[1]["payload"]["policy_version"], "p0")
        self.assertEqual(rows(p)[0]["payload"]["expected_train_ranks"], [0, 1])
        with self.assertRaises(RuntimeError):
            writer.finish()
        with self.assertRaises(FileExistsError):
            EventWriter(p, header(self.root / "again"))

    def test_invalid_header_does_not_create_file(self):
        p = self.root / "trace.jsonl"
        with self.assertRaises(ContractError):
            EventWriter(p, {})
        self.assertFalse(p.exists())

    def test_owner_clock_and_recoverable_finish(self):
        p = self.root / "trace.jsonl"
        times = iter([10, 11, 10, 12, 13])
        writer = EventWriter(p, header(self.root), clock=lambda: next(times))
        errors = []
        def wrong_owner():
            try:
                writer.close()
            except RuntimeError as exc:
                errors.append(exc)
        thread = threading.Thread(target=wrong_owner)
        thread.start()
        thread.join()
        self.assertEqual(len(errors), 1)
        payload = {"iteration": 0, "rollout_id": "r", "policy_version": "p0",
                   "generated_tokens": 8, "sample_count": 2}
        writer.emit("rollout", payload)
        with self.assertRaises(ContractError):
            writer.emit("reward", {"bad": 1})
        with self.assertRaises(ContractError):
            writer.finish("invalid")
        writer.finish("failed", "test")
        self.assertEqual([r["seq"] for r in rows(p)], [0, 1, 2])

    def test_context_terminal_and_original_exception(self):
        p = self.root / "trace.jsonl"
        with self.assertRaises(KeyError):
            with EventWriter(p, header(self.root), clock=lambda: 1):
                raise KeyError("original")
        self.assertEqual(rows(p)[-1]["payload"], {"status": "failed", "reason": "KeyError"})
        p2 = self.root / "second.jsonl"
        with EventWriter(p2, header(self.root / "other"), clock=lambda: 1):
            pass
        self.assertEqual(rows(p2)[-1]["payload"], {"status": "completed"})

    def test_close_failure_does_not_mask_write_or_caller_error(self):
        p = self.root / "trace.jsonl"
        writer = EventWriter(p, header(self.root), clock=lambda: 1)
        class BrokenFile:
            def write(self, value):
                raise OSError("write failed")
            def close(self):
                raise OSError("close failed")
        writer._file.close()
        writer._file = BrokenFile()
        with self.assertRaisesRegex(OSError, "write failed"):
            writer.finish()
        self.assertTrue(writer._closed)
        p2 = self.root / "second.jsonl"
        writer2 = EventWriter(p2, header(self.root / "other"), clock=lambda: 1)
        writer2._file.close()
        writer2._file = BrokenFile()
        with self.assertRaisesRegex(KeyError, "original"):
            with writer2:
                raise KeyError("original")

    def test_invalid_clock_value_recovers_and_pid_guard_rejects(self):
        ticks = iter([1, "bad", 2, 3])
        writer = EventWriter(self.root / "clock.jsonl", header(self.root), clock=lambda: next(ticks))
        payload = {"iteration": 0, "rollout_id": "r", "policy_version": "p0",
                   "generated_tokens": 8, "sample_count": 2}
        with self.assertRaises(ContractError):
            writer.emit("rollout", payload)
        with patch("rl_fault_proxy.event_writer.os.getpid", return_value=writer._pid + 1):
            with self.assertRaises(RuntimeError):
                writer.emit("rollout", payload)
        writer.emit("rollout", payload)
        writer.finish()
        self.assertEqual([row["seq"] for row in rows(self.root / "clock.jsonl")], [0, 1, 2])

    def test_preparation_interrupt_closes_and_preserves_primary_exception(self):
        ticks = iter([1])
        def interrupted_clock():
            try:
                return next(ticks)
            except StopIteration:
                raise KeyboardInterrupt("clock interrupted")
        writer = EventWriter(self.root / "interrupt.jsonl", header(self.root), clock=interrupted_clock)
        payload = {"iteration": 0, "rollout_id": "r", "policy_version": "p0",
                   "generated_tokens": 8, "sample_count": 2}
        with self.assertRaisesRegex(KeyboardInterrupt, "clock interrupted"):
            writer.emit("rollout", payload)
        self.assertTrue(writer._closed)
        self.assertTrue(writer._file.closed)
        with self.assertRaises(RuntimeError):
            writer.emit("rollout", payload)
