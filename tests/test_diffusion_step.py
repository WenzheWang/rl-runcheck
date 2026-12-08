import json
from pathlib import Path
import shutil
import tempfile
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.diffusion_step import diffusion_step_evidence


FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "diffusion-lora-reload"


class DiffusionStepTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name) / "run"
        shutil.copytree(FIXTURE, self.run)

    def edit(self, file_pid, event, **changes):
        path = self.run / "trace" / f"pid-{file_pid}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if row["event"] == event:
                row.update(changes)
                break
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    def boundary(self, stage, status="blocked"):
        report = diffusion_step_evidence(self.run)
        self.assertEqual(report["check_status"], status)
        self.assertEqual(report["observed_boundary"]["stage"], stage)
        self.assertIsNone(report["root_cause"])

    def test_synthetic_step_passes_as_reported_digest_link(self):
        report = diffusion_step_evidence(self.run)
        self.assertEqual(report["check_status"], "worker_observed")
        self.assertEqual(report["last_verified_stage"], "rollout_consumption")
        self.assertEqual(report["adapter"], "diffusion_lora_step")

    def test_first_stale_publication_and_receiver_links(self):
        self.edit(1001, "publisher_b", sha256="d" * 64)
        self.boundary("publisher_payload")
        self.edit(1001, "publisher_b", sha256="b" * 64)
        self.edit(2002, "receiver_b", sha256="d" * 64)
        self.boundary("ipc_receiver")

    def test_optimizer_tensor_must_match_published_tensor(self):
        self.edit(1001, "publisher_b", name="elsewhere.lora_B.weight")
        with self.assertRaisesRegex(ContractError, "shape/name do not pair"):
            diffusion_step_evidence(self.run)

    def test_explicit_optimizer_context_must_match_publication(self):
        self.edit(1001, "optimizer_before", global_step=0)
        with self.assertRaisesRegex(ContractError, "optimizer_before.global_step does not match"):
            diffusion_step_evidence(self.run)
        self.edit(1001, "optimizer_before", global_step=1)
        self.edit(1001, "optimizer_after", transfer="different-transfer")
        with self.assertRaisesRegex(ContractError, "optimizer_after.transfer does not match"):
            diffusion_step_evidence(self.run)
        self.edit(1001, "optimizer_after", transfer="fixture-step-1")
        self.assertEqual(diffusion_step_evidence(self.run)["check_status"], "worker_observed")

    def test_zero_with_leading_zero_is_success(self):
        (self.run / "exit-code").write_text("00\n")
        self.assertEqual(diffusion_step_evidence(self.run)["check_status"], "worker_observed")

    def test_ambiguous_fields_fail(self):
        path = self.run / "trace" / "pid-2002.jsonl"
        path.write_text(path.read_text().replace('"pid":2002', '"pid":9999,"pid":2002', 1))
        with self.assertRaisesRegex(ContractError, "duplicate"):
            diffusion_step_evidence(self.run)

    def test_invalid_publisher_does_not_assert_an_unobserved_optimizer_update(self):
        self.edit(1001, "publisher_b", finite=False)
        path = self.run / "trace" / "pid-1001.jsonl"
        path.write_text(path.read_text().splitlines()[-1] + "\n")
        with self.assertRaisesRegex(ContractError, "expected one optimizer_before"):
            diffusion_step_evidence(self.run)

    def test_wrong_scale_metadata_and_consumed_digest(self):
        self.edit(2002, "adapter_installed", alpha=8.0)
        self.boundary("adapter_install")
        self.edit(2002, "adapter_installed", alpha=16.0)
        self.edit(2002, "used_active_b", sha256="d" * 64)
        self.boundary("rollout_consumption")

    def test_absent_consumption_is_missing_evidence(self):
        path = self.run / "trace" / "pid-2002.jsonl"
        path.write_text("\n".join(line for line in path.read_text().splitlines()
                                  if '"used_active_b"' not in line) + "\n")
        self.boundary("rollout_consumption", "awaiting_evidence")

    def test_malformed_and_unpaired_inputs_fail(self):
        self.edit(2002, "receiver_b", pid=9999)
        with self.assertRaisesRegex(ContractError, "PID does not match"):
            diffusion_step_evidence(self.run)
        self.edit(2002, "receiver_b", pid=2002)
        path = self.run / "trace" / "pid-2002.jsonl"
        path.write_text(path.read_text() + path.read_text().splitlines()[0] + "\n")
        with self.assertRaisesRegex(ContractError, "expected one receiver_b"):
            diffusion_step_evidence(self.run)

    def test_orphaned_transfer_is_input_error(self):
        self.edit(2002, "receiver_b", transfer="never-published")
        with self.assertRaisesRegex(ContractError, "transfer has no publication"):
            diffusion_step_evidence(self.run)

    def test_exit_and_missing_trace_are_distinct(self):
        (self.run / "exit-code").write_text("1\n")
        self.boundary("job_exit")
        (self.run / "exit-code").write_text("0\n")
        shutil.rmtree(self.run / "trace")
        with self.assertRaisesRegex(ContractError, "no pid"):
            diffusion_step_evidence(self.run)


if __name__ == "__main__":
    unittest.main()
