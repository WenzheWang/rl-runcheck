import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rl_fault_proxy.checks import assess
from rl_fault_proxy.contracts import ContractError, load_json
from rl_fault_proxy.demo_probe import create_demo
from rl_fault_proxy.native_probe import bindings_hash, import_native_probe


class NativeProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = create_demo(Path(tmp.name) / "fixture")
        self.source = self.paths["source_dir"]
        self.manifest = load_json(self.paths["manifest"])
        self.spec = load_json(self.paths["spec"])

    def mutate(self, name, fn):
        path = self.source / name
        obj = load_json(path)
        fn(obj)
        path.write_text(json.dumps(obj))

    def run_import(self):
        evidence, receipt = import_native_probe(self.manifest, self.source, self.spec)
        return evidence, receipt, assess(self.manifest, evidence)

    def two_rank_fixture(self):
        self.mutate("contract.json", lambda obj: obj.update(batch_size=2))
        self.spec["contract_sha256"] = hashlib.sha256((self.source / "contract.json").read_bytes()).hexdigest()
        for rid in (0, 1):
            self.mutate(f"pairs-{rid}-rank-0.json", lambda obj: obj.update(dp_size=2))
            shard = load_json(self.source / f"pairs-{rid}-rank-0.json")
            shard.update(rank=1, dp_rank=1)
            row = shard["samples"][0]
            row.update(token_hash=hashlib.sha256(b"[4,5,6]").hexdigest(),
                       response_token_ids=[5, 6], train_log_probs=[-2, -3], rollout_log_probs=[-2, -3])
            (self.source / f"pairs-{rid}-rank-1.json").write_text(json.dumps(shard))
            rollout = {key: row[key] for key in ("token_hash", "response_length", "loss_mask")}
            rollout["weight_versions"] = [str(rid)]
            self.mutate(f"rollout-{rid}.json", lambda obj: obj["samples"].append(rollout))
            forward = {key: value for key, value in row.items() if key not in ("total_length", "response_token_ids")}
            (self.source / f"forward-{rid}-rank-1-mb-0.json").write_text(json.dumps({"samples": [forward]}))
            self.mutate(f"weights-{rid}-rank-0.json", lambda obj: obj.update(world_size=2))
            weight = load_json(self.source / f"weights-{rid}-rank-0.json")
            weight.update(rank=1, sample_digest=hashlib.sha256(f"rank1-{rid}".encode()).hexdigest())
            (self.source / f"weights-{rid}-rank-1.json").write_text(json.dumps(weight))

    def test_healthy_f_passes_but_l_remains_uncovered(self):
        evidence, receipt, report = self.run_import()
        self.assertEqual([case["verdict"] for case in report["cases"]],
                         ["pass", "pass", "pass", "uncovered"])
        self.assertEqual(report["overall"], "uncovered")
        self.assertEqual(receipt["issues"], [])
        for case in evidence["cases"].values():
            self.assertNotIn("optimizer_updates", case["exposure"])
            self.assertNotIn("full_optimizer", case["capabilities"])
            self.assertNotIn("backbone_update", case["capabilities"])
        self.assertEqual(evidence["cases"]["response-alignment"]["exposure"]["generated_tokens"], 4)

    def test_false_summary_pass_does_not_hide_forward_fault(self):
        self.mutate("forward-1-rank-0-mb-0.json", lambda obj: obj["samples"][0]["train_log_probs"].__setitem__(1, -3))
        self.assertEqual(load_json(self.source / "summary.json")["status"], "PASS")
        evidence, _, report = self.run_import()
        self.assertEqual(report["overall"], "anomaly")
        self.assertEqual(evidence["cases"]["response-alignment"]["metrics"]["forward_max_abs"], [0, 1])

    def test_observed_anomaly_survives_another_missing_round(self):
        case = self.manifest["cases"][0]
        case["requires_capabilities"] = ["response_logprob_forward"]
        case["requires_conditions"] = ["observed_fixed_token_round"]
        self.mutate("forward-0-rank-0-mb-0.json", lambda obj: obj["samples"][0]["train_log_probs"].__setitem__(1, -3))
        (self.source / "forward-1-rank-0-mb-0.json").unlink()
        _, _, report = self.run_import()
        self.assertEqual(report["cases"][0]["verdict"], "anomaly")

    def test_complete_condition_does_not_follow_partial_observation(self):
        case = self.manifest["cases"][0]
        case["requires_conditions"] = ["complete_two_round_forward"]
        case["checks"] = [{"metric": "native_process_success", "min": 1}]
        (self.source / "forward-1-rank-0-mb-0.json").unlink()
        _, _, report = self.run_import()
        self.assertEqual(report["cases"][0]["verdict"], "uncovered")

    def test_forward_must_match_its_own_rank(self):
        self.two_rank_fixture()
        self.assertEqual(self.run_import()[2]["cases"][0]["verdict"], "pass")
        first = self.source / "forward-0-rank-0-mb-0.json"
        second = self.source / "forward-0-rank-1-mb-0.json"
        a, b = first.read_bytes(), second.read_bytes()
        first.write_bytes(b)
        second.write_bytes(a)
        _, receipt, report = self.run_import()
        self.assertEqual(report["cases"][0]["verdict"], "unknown")
        self.assertTrue(any("mismatch for rank" in issue for issue in receipt["issues"]))

    def test_weight_set_must_cover_observed_pair_ranks(self):
        self.two_rank_fixture()
        self.assertEqual(self.run_import()[2]["cases"][1]["verdict"], "pass")
        (self.source / "weights-1-rank-1.json").unlink()
        self.mutate("weights-1-rank-0.json", lambda obj: obj.update(world_size=1))
        _, receipt, report = self.run_import()
        self.assertEqual(report["cases"][1]["verdict"], "unknown")
        self.assertTrue(any("omit observed pair ranks" in issue for issue in receipt["issues"]))

    def test_response_ids_must_match_native_shape(self):
        self.mutate("pairs-0-rank-0.json", lambda obj: obj["samples"][0].update(response_token_ids=[]))
        self.assertEqual(self.run_import()[2]["cases"][0]["verdict"], "unknown")

    def test_forward_microbatch_gap_is_not_complete(self):
        (self.source / "forward-0-rank-0-mb-0.json").rename(self.source / "forward-0-rank-0-mb-1.json")
        self.assertEqual(self.run_import()[2]["cases"][0]["verdict"], "unknown")

    def test_actual_forward_shape_has_no_total_length(self):
        row = load_json(self.source / "forward-0-rank-0-mb-0.json")["samples"][0]
        self.assertNotIn("total_length", row)
        self.assertEqual(self.run_import()[2]["cases"][0]["verdict"], "pass")

    def test_rollout_id_mismatch_not_silently_accepted(self):
        self.mutate("pairs-1-rank-0.json", lambda obj: obj.update(rollout_id=0))
        _, _, report = self.run_import()
        self.assertEqual(report["cases"][0]["verdict"], "unknown")

    def test_missing_forward_and_missing_rank_never_pass(self):
        (self.source / "forward-1-rank-0-mb-0.json").unlink()
        _, receipt, report = self.run_import()
        self.assertEqual(report["cases"][0]["verdict"], "unknown")
        self.assertTrue(receipt["issues"])
        self.mutate("pairs-0-rank-0.json", lambda obj: obj.update(dp_size=2))
        _, _, report = self.run_import()
        self.assertEqual(report["cases"][0]["verdict"], "unknown")

    def test_mask_and_forward_reference_mismatch_fail_closed(self):
        self.mutate("forward-0-rank-0-mb-0.json", lambda obj: obj["samples"][0].update(loss_mask=[1, 0]))
        _, receipt, report = self.run_import()
        self.assertEqual(report["cases"][0]["verdict"], "unknown")
        self.assertTrue(any("mismatch" in issue for issue in receipt["issues"]))
        self.mutate("forward-0-rank-0-mb-0.json", lambda obj: obj["samples"][0].update(loss_mask=[1, 1], rollout_log_probs=[-1, -3]))
        _, _, report = self.run_import()
        self.assertEqual(report["cases"][0]["verdict"], "unknown")

    def test_stale_policy_and_missing_versions(self):
        self.mutate("rollout-1.json", lambda obj: obj["samples"][0].update(weight_versions=["0"]))
        _, _, report = self.run_import()
        self.assertEqual(report["cases"][1]["verdict"], "anomaly")
        self.mutate("rollout-1.json", lambda obj: obj["samples"][0].update(weight_versions=[]))
        _, _, report = self.run_import()
        self.assertEqual(report["cases"][1]["verdict"], "unknown")

    def test_missing_or_stale_weight_fingerprint(self):
        first = load_json(self.source / "weights-0-rank-0.json")["sample_digest"]
        self.mutate("weights-1-rank-0.json", lambda obj: obj.update(sample_digest=first))
        _, _, report = self.run_import()
        self.assertEqual(report["cases"][1]["verdict"], "anomaly")
        (self.source / "weights-1-rank-0.json").unlink()
        _, _, report = self.run_import()
        self.assertEqual(report["cases"][1]["verdict"], "unknown")

    def test_process_failure_and_rank_error_observable(self):
        self.mutate("process.json", lambda obj: obj.update(returncode=1))
        (self.source / "error-1-rank-0.json").write_text('{"error":"synthetic nonfinite probe failure"}')
        _, _, report = self.run_import()
        self.assertEqual(report["cases"][2]["verdict"], "anomaly")

    def test_cfg_pin_bindings_and_unsupported_contract(self):
        self.mutate("contract.json", lambda obj: obj.update(mode="fixed"))
        with self.assertRaisesRegex(ContractError, "hash mismatch"):
            self.run_import()
        self.spec["contract_sha256"] = hashlib.sha256((self.source / "contract.json").read_bytes()).hexdigest()
        _, _, report = self.run_import()
        self.assertEqual(report["cases"][1]["verdict"], "uncovered")
        self.manifest["model"]["revision"] = "another-model-revision"
        with self.assertRaisesRegex(ContractError, "bindings mismatch"):
            self.run_import()

    def test_no_pt_loading_or_executing_producer(self):
        (self.source / "grad-0-0.pt").write_bytes(b"not a pickle; must never be read")
        (self.source / "execute.py").write_text("raise RuntimeError('must not run')")
        _, receipt, report = self.run_import()
        self.assertEqual(report["cases"][0]["verdict"], "pass")
        self.assertNotIn("grad-0-0.pt", {a["path"] for a in receipt["artifacts"]})

    def test_unsupported_metric_stays_unknown_and_modes_uncovered(self):
        self.manifest["cases"][0]["checks"] = [{"metric": "grad_norm", "min": 1e-12}]
        self.spec["bindings_sha256"] = bindings_hash(self.manifest)
        evidence, _, report = self.run_import()
        self.assertEqual(report["cases"][0]["verdict"], "unknown")
        for mode in ("R", "S", "L"):
            manifest = copy.deepcopy(self.manifest)
            manifest["cases"][0]["mode"] = mode
            # run_id and canonical manifest binding are recomputed by importer.
            evidence, _ = import_native_probe(manifest, self.source, self.spec)
            self.assertEqual(assess(manifest, evidence)["cases"][0]["verdict"], "uncovered")

    def test_masked_nonfinite_and_duplicate_keys_not_accepted(self):
        self.mutate("pairs-0-rank-0.json", lambda obj: obj["samples"][0].update(train_log_probs=[float("nan"), -2]))
        _, receipt, report = self.run_import()
        self.assertEqual(report["cases"][0]["verdict"], "unknown")
        self.assertTrue(any("nonstandard JSON" in issue for issue in receipt["issues"]))
        (self.source / "pairs-0-rank-0.json").write_text('{"dp_size":1,"dp_size":1}')
        _, _, report = self.run_import()
        self.assertEqual(report["cases"][0]["verdict"], "unknown")

    def test_symlink_inputs_rejected(self):
        path = self.source / "rollout-0.json"
        saved = path.read_bytes()
        path.unlink()
        target = self.source / "other.json"
        target.write_bytes(saved)
        path.symlink_to(target)
        with self.assertRaisesRegex(ContractError, "regular probe artifact"):
            self.run_import()

    def test_source_mutation_during_snapshot_rejected(self):
        original_read = Path.read_bytes

        def mutate_after_read(path):
            data = original_read(path)
            if path == self.source / "contract.json":
                path.write_bytes(data + b" ")
            return data

        with patch.object(Path, "read_bytes", mutate_after_read):
            with self.assertRaisesRegex(ContractError, "changed during snapshot"):
                self.run_import()

    def test_implausible_world_size_does_not_allocate_by_declared_size(self):
        self.mutate("weights-1-rank-0.json", lambda obj: obj.update(world_size=10**30))
        _, receipt, report = self.run_import()
        self.assertEqual(report["cases"][1]["verdict"], "unknown")
        self.assertTrue(any("missing parameter fingerprint rank" in issue for issue in receipt["issues"]))


if __name__ == "__main__":
    unittest.main()
