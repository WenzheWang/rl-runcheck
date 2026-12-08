import hashlib
import unittest

from rl_fault_proxy.allocation_cost import allocation_cost


class AllocationCostTests(unittest.TestCase):
    def test_synthetic_cpu_gpu_archive_handles_memory_units_and_steps(self):
        raw = (b"JobID|State|Elapsed|AllocTRES|\n"
               b"1|COMPLETED|00:00:10|billing=2,cpu=2,mem=3G,node=1|\n"
               b"1.batch|COMPLETED|00:00:10|cpu=2,mem=3G|\n"
               b"2|FAILED|00:00:20|billing=2,cpu=2,mem=1000Mc,gres/gpu=1,node=1|\n"
               b"2.extern|COMPLETED|00:00:20|gres/gpu=1|\n")
        result = allocation_cost(raw, ["1", "2"])
        self.assertEqual(result["source_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual([job["device_count"] for job in result["jobs"]], [0, 1])
        self.assertIsNone(result["summary"]["wall_span_seconds"])
        self.assertTrue(result["summary"]["complete"])
        self.assertEqual(result["summary"]["total_job_elapsed_seconds"], 30)
        self.assertEqual(result["summary"]["failed_job_elapsed_seconds"], 20)
        self.assertEqual(result["summary"]["total_device_seconds"], 20)
        self.assertEqual(result["complete_card_hours"], 20 / 3600)

    def test_synthetic_no_tres_archive_keeps_wall_but_unknown_card_hours(self):
        raw = (b"JobID|State|Elapsed|Start|End|Partition\n"
               b"1|FAILED|00:00:10|2024-01-01T00:00:00|2024-01-01T00:00:10|GPU\n"
               b"2|COMPLETED|00:00:10|2024-01-01T00:00:05|2024-01-01T00:00:15|GPU\n"
               b"3|COMPLETED|00:00:05|2024-01-01T00:00:20|2024-01-01T00:00:25|GPU\n")
        result = allocation_cost(raw, ["1", "2", "3"])
        self.assertTrue(all(job["device_count"] is None for job in result["jobs"]))
        summary = result["summary"]
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["total_job_elapsed_seconds"], 25)
        self.assertEqual(summary["failed_job_elapsed_seconds"], 10)
        self.assertEqual(summary["wall_span_seconds"], 25)
        self.assertEqual(summary["execution_union_seconds"], 20)
        self.assertEqual(summary["between_execution_gap_seconds"], 5)
        self.assertIsNone(summary["total_device_seconds"])

    def test_trailing_separator_elapsedraw_and_typed_generic_are_not_doubled(self):
        raw = ("JobID|State|ElapsedRaw|Elapsed|AllocTRES|\n"
               "10|COMPLETED|90061|00:00:00|cpu=4,gres/gpu=2,gres/gpu:a800=2|\n").encode()
        result = allocation_cost(raw, ["10"])
        self.assertEqual(result["jobs"][0]["elapsed_seconds"], 90061)
        self.assertEqual(result["summary"]["total_device_seconds"], 180122)
        self.assertEqual(allocation_cost(raw, ["10"], resource="gres/gpu:a800")["summary"]["total_device_seconds"], 180122)
        mismatch = raw.replace(b"gres/gpu:a800=2", b"gres/gpu:a800=1")
        self.assertIsNone(allocation_cost(mismatch, ["10"])["summary"]["total_device_seconds"])

    def test_elapsed_format_failure_and_nonterminal_are_incomplete(self):
        raw = ("JobID|State|Elapsed|AllocTRES\n"
               "1|CANCELLED by 42|1-01:02:03|cpu=4,gres/npu=2\n"
               "2|RUNNING|00:00:12|cpu=4,gres/npu=1\n"
               "3|FAILED|Unknown|cpu=4,gres/npu=1\n").encode()
        result = allocation_cost(raw, ["1", "2", "3"], resource="gres/npu")
        self.assertEqual(result["jobs"][0]["elapsed_seconds"], 90123)
        self.assertEqual(result["jobs"][0]["device_seconds"], 180246)
        self.assertTrue(result["jobs"][0]["complete"])
        self.assertFalse(result["jobs"][1]["complete"])
        self.assertFalse(result["jobs"][2]["complete"])
        self.assertIsNone(result["summary"]["total_job_elapsed_seconds"])
        self.assertIsNone(result["summary"]["total_device_seconds"])
        self.assertIsNone(result["summary"]["failed_job_elapsed_seconds"])

    def test_missing_parent_duplicate_and_step_id_rejected(self):
        raw = b"JobID|State|Elapsed|AllocTRES\n1.batch|COMPLETED|1|cpu=1\n"
        with self.assertRaisesRegex(ValueError, "missing parent"):
            allocation_cost(raw, ["1"])
        with self.assertRaisesRegex(ValueError, "whole-job"):
            allocation_cost(raw, ["1.batch"])
        duplicate = b"JobID|State\n1|COMPLETED\n1|FAILED\n"
        with self.assertRaisesRegex(ValueError, "duplicate parent"):
            allocation_cost(duplicate, ["1"])
        with self.assertRaisesRegex(ValueError, "unique"):
            allocation_cost(duplicate, ["1", "1"])

    def test_cpu_zero_requires_parseable_tres_and_typed_requires_type(self):
        raw = b"JobID|State|Elapsed|AllocTRES\n1|COMPLETED|10|cpu=4,node=1\n"
        self.assertEqual(allocation_cost(raw, ["1"])["summary"]["total_device_seconds"], 0)
        raw_missing = raw.replace(b"cpu=4,node=1", b"")
        self.assertIsNone(allocation_cost(raw_missing, ["1"])["summary"]["total_device_seconds"])
        generic_only = raw.replace(b"cpu=4,node=1", b"cpu=4,gres/gpu=1")
        self.assertIsNone(allocation_cost(generic_only, ["1"], resource="gres/gpu:a800")["summary"]["total_device_seconds"])

    def test_inconsistent_timestamps_cannot_establish_wall_span(self):
        raw = (b"JobID|State|Elapsed|Start|End|AllocTRES\n"
               b"1|COMPLETED|00:00:10|2026-01-01T00:00:00|2026-01-01T00:00:09|cpu=2\n")
        result = allocation_cost(raw, ["1"])
        self.assertIsNone(result["summary"]["wall_span_seconds"])
        self.assertEqual(result["summary"]["total_device_seconds"], 0)

    def test_mixed_naive_and_aware_timestamps_are_unknown_not_exception(self):
        raw = (b"JobID|State|Elapsed|Start|End|AllocTRES\n"
               b"1|COMPLETED|10|2024-01-01T00:00:00|2024-01-01T00:00:10+00:00|cpu=2\n")
        result = allocation_cost(raw, ["1"])
        self.assertIsNone(result["summary"]["wall_span_seconds"])
        self.assertEqual(result["summary"]["total_device_seconds"], 0)
