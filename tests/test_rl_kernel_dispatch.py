import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl_fault_proxy.cli import main
from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.rl_kernel_dispatch import audit


class KernelDispatchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.readbacks = self.root / "readbacks"
        self.readbacks.mkdir()
        self.spec = {"schema_version": 1, "source_commit": "a" * 40,
                     "run_id": "synthetic-run", "workers": {}}

    def write(self, name, framework, target, *, case="R/R", fallback=False, calls=3,
              run_id="synthetic-run"):
        operator = {"call_count": calls, "case_id": case, "implementation": "rl_kernel",
                    "backend_id": "rlkernel.test", "provenance": {}}
        if fallback is not None:
            operator["provenance"]["fallback"] = fallback
        record = {"framework": framework, "target": target, "fallbacks": [],
                  "operators": {"logp": operator}, "installed_hooks": {"logp": {}}}
        if run_id is not None:
            record["run_id"] = run_id
        raw = json.dumps(record).encode()
        (self.readbacks / name).write_bytes(raw)
        self.spec["workers"][name] = {"sha256": sha256(raw).hexdigest(), "framework": framework,
                                      "operators": {"logp": "R/R"}}

    def test_actual_calls_and_both_endpoints_required_for_coverage(self):
        self.write("actor.json", "megatron", "training")
        self.assertFalse(audit(self.spec, self.readbacks)["declares_training_and_rollout"])
        self.write("rollout.json", "vllm", "rollout")
        result = audit(self.spec, self.readbacks)
        self.assertEqual(result["status"], "verified")
        self.assertTrue(result["declares_training_and_rollout"])
        self.assertEqual(result["workers"]["rollout.json"]["operators"]["logp"]["call_count"], 3)

    def test_zero_calls_and_missing_fallback_are_unverified(self):
        for kwargs in ({"calls": 0}, {"fallback": None}):
            with self.subTest(kwargs=kwargs):
                self.write("actor.json", "megatron", "training", **kwargs)
                self.assertEqual(audit(self.spec, self.readbacks)["status"], "unverified")

    def test_fallback_or_wrong_cases_are_rejected(self):
        self.write("actor.json", "megatron", "training")
        for kwargs in ({"fallback": True}, {"case": "P/P"}):
            with self.subTest(kwargs=kwargs):
                self.write("rollout.json", "vllm", "rollout", **kwargs)
                self.assertEqual(audit(self.spec, self.readbacks)["status"], "rejected")
        spec_file = self.root / "spec.json"
        spec_file.write_text(json.dumps(self.spec))
        self.assertEqual(main(["check-rl-kernel-dispatch", str(spec_file), str(self.readbacks)]), 1)

    def test_pin_and_inventory_fail_closed(self):
        self.write("actor.json", "megatron", "training")
        (self.readbacks / "unexpected.json").write_text("{}")
        with self.assertRaisesRegex(ContractError, "inventory"):
            audit(self.spec, self.readbacks)
        (self.readbacks / "unexpected.json").unlink()
        (self.readbacks / "actor.json").write_text("{}")
        with self.assertRaisesRegex(ContractError, "SHA-256"):
            audit(self.spec, self.readbacks)

    def test_manifest_does_not_establish_the_worker_run_id(self):
        self.write("actor.json", "megatron", "training", run_id=None)
        result = audit(self.spec, self.readbacks)
        self.assertEqual(result["reported_dispatch_status"], "verified")
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["missing_worker_run_ids"], ["actor.json"])
        self.write("actor.json", "megatron", "training", run_id="a-different-run")
        with self.assertRaisesRegex(ContractError, "identity"):
            audit(self.spec, self.readbacks)
