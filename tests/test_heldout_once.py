"""One-shot evaluator custody and fail-closed settlement tests."""

import contextlib
import copy
import io
import json
import multiprocessing
from pathlib import Path
import tempfile
import unittest

from rl_fault_proxy.heldout_once import (
    EvaluationConsumedError, evaluate, evaluate_target, initialize, main, status,
)
from rl_fault_proxy.contracts import ContractError, canonical_hash
from rl_fault_proxy.probe_search import fit
from rl_fault_proxy.tool_benchmark import suite_sha256
from test_tool_benchmark import fixture


def _competing_evaluation(task_dir, queue):
    try:
        queue.put(evaluate(task_dir)["status"])
    except EvaluationConsumedError:
        queue.put("already_consumed")


class HeldoutOnceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.task = root / "private_task"
        development = {
            "schema_version": 1, "task_id": "fault-check", "split": "development",
            "cost_unit": "calls", "probes": [{"id": "a", "cost": 1}],
            "cases": [
                {"id": "d-fault", "group_id": "d1", "truth": "fault",
                 "outcomes": {"a": "alert"}},
                {"id": "d-healthy", "group_id": "d2", "truth": "healthy",
                 "outcomes": {"a": "clear"}},
            ],
        }
        heldout = json.loads(json.dumps(development))
        heldout["split"] = "heldout"
        heldout["cases"][0].update(id="h-fault", group_id="h1")
        heldout["cases"][1].update(id="h-healthy", group_id="h2")
        values = {"workload": b"fixed workload bytes", "development": development,
                  "fit": fit(development), "heldout": heldout}
        self.paths = {}
        for name, value in values.items():
            path = root / (name + ".json")
            path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
            self.paths[name] = path

    def initialize(self, scope=None):
        return initialize(self.task, workload=self.paths["workload"],
                          development=self.paths["development"],
                          frozen_fit=self.paths["fit"], heldout=self.paths["heldout"], target_scope=scope)

    def target_inputs(self, wall_budget=24000):
        suite, baseline, candidate = fixture()
        suite["task_id"] = "fault-check"
        suite["limits"]["max_total_job_wall_time_s"] = wall_budget
        frozen_fit = json.loads(self.paths["fit"].read_text())
        baseline_strategy = "b" * 64
        implementation = "c" * 64
        candidate_strategy = canonical_hash({"fit_sha256": canonical_hash(frozen_fit),
                                             "implementation_sha256": implementation})
        for arm, strategy in ((baseline, baseline_strategy), (candidate, candidate_strategy)):
            arm["suite_sha256"] = suite_sha256(suite)
            arm["model"].update(task_id=suite["task_id"], id="registered-target")
            arm["strategy_sha256"] = strategy
        scope = dict(schema_version=1, task_id=suite["task_id"], suite_sha256=suite_sha256(suite),
                     workload_sha256=suite["artifact_sha256"], model_id=baseline["model"]["id"],
                     parameter_count=baseline["model"]["parameter_count"],
                     hardware=copy.deepcopy(baseline["hardware"]), baseline_strategy_sha256=baseline_strategy,
                     candidate_implementation_sha256=implementation)
        accounting = ("JobID|State|ElapsedRaw|AllocTRES|Comment\n"
                      "1|FAILED|100|gres/gpu=1|baseline\n"
                      "2|COMPLETED|21500|gres/gpu=1|baseline\n"
                      "3|COMPLETED|10800|gres/gpu=1|candidate\n")
        attempt_map = {"schema_version": 1, "resource": "gres/gpu",
                       "baseline": {"run_id": "baseline", "job_ids": ["1", "2"]},
                       "candidate": {"run_id": "candidate", "job_ids": ["3"]}}
        paths = {}
        for key, value in (("scope", scope), ("suite", suite), ("baseline", baseline), ("candidate", candidate),
                           ("attempt_map", attempt_map), ("accounting", accounting),
                           ("workload", "frozen workload fixture bytes v1\n")):
            paths[key] = self.task.parent / f"target-{key}"
            paths[key].write_text(value if isinstance(value, str) else json.dumps(value))
        return paths.pop("scope"), paths

    def test_cli_settles_frozen_target_only_after_heldout_once(self):
        scope, paths = self.target_inputs()
        self.initialize(scope)
        with self.assertRaisesRegex(ContractError, "passed heldout"):
            evaluate_target(self.task, **paths)
        self.assertFalse((self.task / "target-consumed").exists())
        evaluate(self.task)
        arguments = ["evaluate-target", str(self.task)]
        for name, path in paths.items():
            arguments += ["--" + name.replace("_", "-"), str(path)]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(arguments), 0)
        receipt = json.loads(out.getvalue())
        self.assertEqual(receipt["status"], "target_evidence_passed")
        self.assertEqual(set(receipt), {"status", "diagnostic_fit_sha256", "candidate_strategy_sha256",
                                        "target_scope_sha256"})
        detail = json.loads((self.task / "private_target_detail.json").read_text())
        self.assertEqual(detail["comparison"]["allocation_audit"]["baseline"]["summary"]["failed_job_elapsed_seconds"], 100)
        with self.assertRaises(EvaluationConsumedError):
            evaluate_target(self.task, **paths)

    def test_target_checked_fit_cannot_be_substituted(self):
        scope, paths = self.target_inputs()
        self.initialize(scope)
        evaluate(self.task)
        candidate = json.loads(paths["candidate"].read_text())
        candidate["strategy_sha256"] = "a" * 64
        paths["candidate"].write_text(json.dumps(candidate))
        with self.assertRaises(EvaluationConsumedError):
            evaluate_target(self.task, **paths)
        self.assertFalse((self.task / "public_target_result.json").exists())

    def test_new_target_scope_after_registration_is_refused(self):
        scope, paths = self.target_inputs()
        self.initialize(scope)
        evaluate(self.task)
        scope.write_text(scope.read_text() + "\n")
        with self.assertRaises(EvaluationConsumedError):
            evaluate_target(self.task, **paths)
        self.assertFalse((self.task / "public_target_result.json").exists())

    def test_target_cannot_pass_with_unaccounted_candidate_retry(self):
        scope, paths = self.target_inputs()
        self.initialize(scope)
        evaluate(self.task)
        path = paths["accounting"]
        path.write_text(path.read_text() + "4|FAILED|100|gres/gpu=1|candidate\n")
        self.assertEqual(evaluate_target(self.task, **paths)["status"], "target_evidence_incomplete")

    def test_scheduler_elapsed_budget_includes_all_attempts(self):
        scope, paths = self.target_inputs(wall_budget=5000)
        self.initialize(scope)
        evaluate(self.task)
        self.assertEqual(evaluate_target(self.task, **paths)["status"], "keep_baseline")
        report = json.loads((self.task / "private_target_detail.json").read_text())
        self.assertIn("allocated_job_elapsed_budget_exceeded", report["target_decision_reasons"])

    def test_costed_cpu_retry_cannot_hide_slower_candidate(self):
        scope, paths = self.target_inputs()
        self.initialize(scope)
        evaluate(self.task)
        accounting, attempt_map = paths["accounting"], paths["attempt_map"]
        accounting.write_text(accounting.read_text() + "4|FAILED|12000|cpu=1|candidate\n")
        mapping = json.loads(attempt_map.read_text())
        mapping["candidate"]["job_ids"].append("4")
        attempt_map.write_text(json.dumps(mapping))
        self.assertEqual(evaluate_target(self.task, **paths)["status"], "keep_baseline")
        report = json.loads((self.task / "private_target_detail.json").read_text())
        self.assertIn("candidate_uses_more_allocated_job_seconds", report["target_decision_reasons"])

    def test_scoped_export_does_not_ignore_a_parent_with_another_comment(self):
        scope, paths = self.target_inputs()
        self.initialize(scope)
        evaluate(self.task)
        path = paths["accounting"]
        path.write_text(path.read_text() + "4|FAILED|100|gres/gpu=1|candidate-typo\n")
        self.assertEqual(evaluate_target(self.task, **paths)["status"], "target_evidence_incomplete")

    def test_corrupt_registration_after_holdout_consumes_target(self):
        scope, paths = self.target_inputs()
        self.initialize(scope)
        evaluate(self.task)
        (self.task / "registration.json").write_text("invalid")
        with self.assertRaises(EvaluationConsumedError):
            evaluate_target(self.task, **paths)
        self.assertTrue((self.task / "target-consumed").is_file())

    def test_public_result_has_no_heldout_details_and_second_call_rejected(self):
        self.assertFalse(self.initialize()["consumed"])
        self.assertFalse(status(self.task)["consumed"])
        public = evaluate(self.task)
        self.assertEqual(public["status"], "passed_heldout")
        self.assertEqual(public["next_step"], "requires_target_device")
        self.assertNotIn("heldout_effect", json.dumps(public))
        self.assertNotIn("h-fault", json.dumps(public))
        private = json.loads((self.task / "private_detail.json").read_text())
        self.assertEqual(private["heldout_effect"]["correct"], 2)
        self.assertEqual(status(self.task), public)
        with self.assertRaises(EvaluationConsumedError):
            evaluate(self.task)

    def test_changed_registered_bytes_consume_without_public_verdict(self):
        self.initialize()
        self.paths["heldout"].write_bytes(self.paths["heldout"].read_bytes() + b" ")
        with self.assertRaises(EvaluationConsumedError):
            evaluate(self.task)
        self.assertEqual(status(self.task)["status"], "incomplete")
        self.assertTrue((self.task / "private_failure.json").is_file())
        with self.assertRaises(EvaluationConsumedError):
            evaluate(self.task)

    def test_corrupt_registration_is_still_consumed(self):
        self.initialize()
        (self.task / "registration.json").write_text("broken", encoding="utf-8")
        with self.assertRaises(EvaluationConsumedError):
            evaluate(self.task)
        self.assertTrue(status(self.task)["consumed"])
        self.assertEqual(status(self.task)["status"], "incomplete")
        with self.assertRaises(EvaluationConsumedError):
            evaluate(self.task)

    def test_concurrent_call_has_only_one_settlement(self):
        self.initialize()
        context = multiprocessing.get_context("spawn")
        queue = context.Queue()
        workers = [context.Process(target=_competing_evaluation, args=(self.task, queue))
                   for _ in range(2)]
        for worker in workers:
            worker.start()
        results = [queue.get(timeout=15) for _ in workers]
        for worker in workers:
            worker.join(timeout=15)
            self.assertEqual(worker.exitcode, 0)
        self.assertCountEqual(results, ["passed_heldout", "already_consumed"])

    def test_cli_entry_points_and_no_detail_on_stdout(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        arguments = ["init", str(self.task)]
        for name, path in self.paths.items():
            arguments.extend(["--" + name, str(path)])
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            self.assertEqual(main(arguments), 0, stderr.getvalue())
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(main(["evaluate", str(self.task)]), 0)
        self.assertEqual(json.loads(stdout.getvalue())["status"], "passed_heldout")
        self.assertNotIn("heldout_effect", stdout.getvalue())
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(main(["status", str(self.task)]), 0)
        self.assertTrue(json.loads(stdout.getvalue())["consumed"])


if __name__ == "__main__":
    unittest.main()
