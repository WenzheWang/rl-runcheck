"""Forward-loop regressions for incomplete and unsupported evidence."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from rl_fault_proxy import forward_loop
from rl_fault_proxy.contracts import canonical_hash
from rl_fault_proxy.forward_loop import plan_next, plan_reviewed, run_round


class EmptyEvidence(unittest.TestCase):
    def test_incomplete_receipt_does_not_schedule_a_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            receipt = directory / "empty.json"
            receipt.write_text("{}")
            result = run_round(receipt, directory / "state")
            self.assertIn(result["round"]["assessment"]["decision"], {"inspect_evidence", "repair_integrity"})
            self.assertIsNone(plan_next(receipt, directory / "state")["probe"])
            self.assertEqual(result["launched_jobs"], 0)

    def test_invalid_input_cannot_create_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            receipt = directory / "invalid.json"
            for value in ('{"a":1,"a":2}', '{"a":NaN}', "[]"):
                receipt.write_text(value)
                with self.assertRaises(ValueError):
                    run_round(receipt, directory / "state")
            self.assertFalse((directory / "state").exists())

    def test_unrelated_receipt_returns_to_original_workflow_without_claiming_a_fault(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            receipt = directory / "job.json"
            receipt.write_text('{"schema": 2, "state": "FAILED", "stage": "verification"}')
            result = run_round(receipt, directory / "state")
            assessment = result["round"]["assessment"]
            self.assertEqual(assessment["decision"], "inspect_evidence")
            self.assertEqual(assessment["next_action"], "use_original_workflow")
            self.assertIsNone(assessment["baseline_metrics"])
            self.assertIsNone(plan_next(receipt, directory / "state")["fault_boundary"])


class PreflightInheritance(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        sha = lambda value: hashlib.sha256(value.encode()).hexdigest()
        self.profile = {
            "schema_version": 1,
            "scope": "real verl CUDA IPC value+scale named-buffer transport; BF16 materialization",
            "runtime": {"device": "observed device", "torch": "observed torch",
                        "transformers": "observed transformers", "vllm": "observed vllm"},
            "checkpoint_manifest": {"config.json": sha("config"), "model.safetensors": sha("weights")},
            "base_script_sha256": sha("base"), "stock_script_sha256": sha("stock"),
            "matched_script_sha256": sha("matched"),
            "operator_source_sha256": {"operator.py": sha("operator")},
            "paged_config": {"block_size": 4, "fa_version": 3, "num_splits": 2,
                             "cache_strides": [32, 16, 8, 2, 1], "scale": 0.5},
            "stock_probe": "stock.py", "matched_probe": "matched.py",
        }
        self.preflight = {
            "schema_version": 1, "phase": "before_collect",
            "runtime": deepcopy(self.profile["runtime"]),
            "checkpoint_manifest": deepcopy(self.profile["checkpoint_manifest"]),
            "scope": self.profile["scope"],
            "base_script_sha256": self.profile["base_script_sha256"],
            "collector": {"kind": "stock", "script_sha256": self.profile["stock_script_sha256"]},
            "planned_contract": {"axis": 1, "group": 32, "value_format": "E4M3FN",
                                 "scale_format": "E8M0", "materialization": "BF16",
                                 "parallelism": "TP1"},
        }
        self.state = self.root / "state"

    def plan(self, receipt=None, *, profile=None):
        path = self.root / "preflight.json"
        path.write_text(json.dumps(receipt if receipt is not None else self.preflight))
        return forward_loop.plan_preflight(path, self.state,
                                           profile=self.profile if profile is None else profile)

    def add_history(self, scope, update="matched_forward", *, settled=1, judge=None):
        self.state.mkdir(exist_ok=True)
        judge = judge or forward_loop._implementation(self.profile)
        baseline, candidate = "a" * 64, "b" * 64
        rid = forward_loop._round_id(judge, baseline, candidate)
        record = {"id": rid, "judge_sha256": judge, "baseline_sha256": baseline,
                  "candidate_sha256": candidate, "scope_sha256": scope,
                  "selected_for_this_case": "matched_forward" if update == "matched_forward" else None,
                  "assessment": {"scope_sha256": scope, "candidate_metrics": {"tokens": 48},
                                 "decision": "adopt_for_diagnostics" if update == "matched_forward"
                                 else "keep_default"}}
        db = sqlite3.connect(self.state / "forward-rounds.sqlite3")
        db.execute("CREATE TABLE IF NOT EXISTS rounds (seq INTEGER PRIMARY KEY, id TEXT UNIQUE, "
                   "judge TEXT, baseline TEXT, scope TEXT, settled INTEGER, "
                   "update_policy TEXT, payload TEXT)")
        db.execute("INSERT INTO rounds(id,judge,baseline,scope,settled,update_policy,payload) "
                   "VALUES(?,?,?,?,?,?,?)", (rid, judge, baseline, scope, settled, update,
                                              json.dumps(record)))
        db.commit()
        db.close()
        return rid

    def test_no_history_uses_stock_without_creating_state(self):
        result = self.plan()
        self.assertEqual((result["stock_no_history_control"], result["probe"],
                          result["changed_action"], result["history_status"]),
                         ("stock.py", "stock.py", "none", "no_eligible_history"))
        self.assertIsNone(result["inherited_from_round"])
        self.assertEqual((result["launched_jobs"], result["production_promotion"]), (0, False))
        self.assertIn("same-policy", result["required_new_evidence"])
        self.assertFalse(self.state.exists())

    def test_settled_history_maps_stock_or_matched_preflight_to_full_receipt_scope(self):
        full = {"checkpoint_manifest": self.profile["checkpoint_manifest"],
                "runtime": self.profile["runtime"], "script_sha256": self.profile["stock_script_sha256"],
                "base_script_sha256": self.profile["base_script_sha256"], "scope": self.profile["scope"],
                "epochs": [{"label": label, "epoch": epoch,
                            "sender_payload": {"axis": 1, "group": 32, "value_format": "E4M3FN",
                                               "scale_format": "E8M0"}}
                           for label, epoch in (("baseline", 0), ("repeat", 0), ("updated", 1))]}
        scope = forward_loop.forward_candidate._scope(full, canonical_hash(self.profile))
        self.assertEqual(self.plan()["scope_sha256"], scope)
        rid = self.add_history(scope)
        matched = deepcopy(self.preflight)
        matched["collector"] = {"kind": "matched", "script_sha256": self.profile["matched_script_sha256"]}
        result = self.plan(matched)
        self.assertEqual((result["probe"], result["inherited_from_round"],
                          result["changed_action"], result["stock_no_history_control"]),
                         ("matched.py", rid, "use_matched_probe", "stock.py"))
        self.assertEqual(result["history_status"], "inherited_settled_round")

    def test_mismatch_and_unsettled_history_fail_closed(self):
        scope = self.plan()["scope_sha256"]
        self.add_history(scope, settled=0)
        self.assertEqual((self.plan()["probe"], self.plan()["history_status"], self.plan()["next_action"]),
                         (None, "history_not_admitted", "use_original_workflow"))
        changed = deepcopy(self.preflight)
        changed["runtime"]["torch"] = "different"
        result = self.plan(changed)
        self.assertEqual((result["probe"], result["next_action"]), (None, "use_original_workflow"))
        changed = deepcopy(self.preflight)
        changed["planned_contract"]["parallelism"] = "TP2"
        self.assertIsNone(self.plan(changed)["probe"])
        changed = deepcopy(self.preflight)
        changed["collector"]["script_sha256"] = "c" * 64
        self.assertIsNone(self.plan(changed)["probe"])
        changed = deepcopy(self.preflight)
        changed["planned_contract"]["axis"] = True
        self.assertIsNone(self.plan(changed)["probe"])

    def test_changed_judge_does_not_inherit_old_round(self):
        scope = self.plan()["scope_sha256"]
        self.add_history(scope, judge="f" * 64)
        result = self.plan()
        self.assertEqual((result["probe"], result["inherited_from_round"],
                          result["history_status"]),
                         ("stock.py", None, "no_eligible_history"))

    def test_unreadable_history_never_supplies_executable_probe(self):
        self.state.mkdir()
        (self.state / "forward-rounds.sqlite3").write_bytes(b"not a database")
        result = self.plan()
        self.assertEqual((result["probe"], result["history_status"], result["next_action"]),
                         (None, "history_unreadable", "use_original_workflow"))

    def test_settled_stock_result_remains_stock(self):
        scope = self.plan()["scope_sha256"]
        rid = self.add_history(scope, update="stock_forward")
        result = self.plan()
        self.assertEqual((result["probe"], result["inherited_from_round"],
                          result["changed_action"]), ("stock.py", rid, "none"))

    def test_cli_preflight_is_explicit_and_read_only(self):
        receipt = self.root / "preflight.json"
        receipt.write_text(json.dumps(self.preflight))
        profile = self.root / "profile.json"
        profile.write_text(json.dumps(self.profile))
        parser = argparse.ArgumentParser()
        forward_loop.add_arguments(parser)
        args = parser.parse_args([str(receipt), "--state-dir", str(self.state),
                                  "--profile", str(profile), "--preflight"])
        self.assertEqual(forward_loop.execute(args)["probe"], "stock.py")
        self.assertFalse(self.state.exists())


class ReviewedDiagnostic(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.baseline = self.root / "stock.json"
        self.baseline.write_text("{}")
        self.state = self.root / "state"
        self.scope = "a" * 64
        self.judge = "b" * 64
        self.baseline_sha = hashlib.sha256(self.baseline.read_bytes()).hexdigest()
        self.candidate_sha = "d" * 64
        self.round_id = forward_loop._round_id(self.judge, self.baseline_sha, self.candidate_sha)
        self.profile = {"stock_probe": "stock.py", "matched_probe": "matched.py"}
        self.assessment = {"scope_sha256": self.scope, "decision": "request_matched_replay",
                           "next_action": "request_matched_replay", "reason": "fresh evidence",
                           "evidence": {}}

    def plan(self, decision=None, *, judge=None, assessment=None):
        with patch.object(forward_loop.forward_candidate, "load_profile", return_value=self.profile), \
                patch.object(forward_loop.forward_candidate, "decide",
                             return_value=assessment or self.assessment), \
                patch.object(forward_loop, "_implementation", return_value=judge or self.judge):
            return plan_reviewed(self.baseline, self.state, owner_decision=decision, profile=self.profile)

    def decision(self, **changes):
        data = {"schema_version": 1, "action": "approve", "scope_sha256": self.scope,
                "judge_sha256": self.judge, "round_id": self.round_id,
                "round_sha256": canonical_hash(self.round_record(self.candidate_sha)),
                "evidence_ref": "owner-reviewed-evidence/decision-1",
                "evidence_sha256": hashlib.sha256(b"reviewed evidence").hexdigest()}
        data.update(changes)
        path = self.root / "owner-decision.json"
        path.write_text(json.dumps(data))
        return path

    def round_record(self, candidate_sha):
        rid = forward_loop._round_id(self.judge, self.baseline_sha, candidate_sha)
        return {"id": rid, "judge_sha256": self.judge,
                "baseline_sha256": self.baseline_sha, "scope_sha256": self.scope,
                "candidate_sha256": candidate_sha, "selected_for_this_case": "matched_forward",
                "assessment": {"decision": "adopt_for_diagnostics"}}

    def add_round(self, candidate_sha=None, *, update="matched_forward"):
        self.state.mkdir(exist_ok=True)
        db = sqlite3.connect(self.state / "forward-rounds.sqlite3")
        db.execute("CREATE TABLE IF NOT EXISTS rounds (seq INTEGER PRIMARY KEY, id TEXT UNIQUE, "
                   "judge TEXT, baseline TEXT, scope TEXT, settled INTEGER, "
                   "update_policy TEXT, payload TEXT)")
        record = self.round_record(candidate_sha or self.candidate_sha)
        rid = record["id"]
        db.execute("INSERT INTO rounds(id,judge,baseline,scope,settled,update_policy,payload) "
                   "VALUES(?,?,?,?,?,?,?)",
                   (rid, self.judge, self.baseline_sha, self.scope, 1, update, json.dumps(record)))
        db.commit()
        db.close()

    def test_no_decision_and_revoke_use_stock_even_with_approved_experimental_round(self):
        self.add_round()
        self.assertEqual(self.plan()["probe"], "stock.py")
        self.assertEqual(self.plan(self.root / "absent-decision.json")["probe"], "stock.py")
        revoked = self.plan(self.decision(action="revoke"))
        self.assertEqual((revoked["recipe"], revoked["review_status"]), ("stock_forward", "revoked"))

    def test_exact_round_selection_ignores_newer_experimental_round(self):
        self.add_round()
        selected = self.plan(self.decision())
        self.assertEqual((selected["probe"], selected["reviewed_round_id"]),
                         ("matched.py", self.round_id))
        self.add_round("f" * 64)
        again = self.plan(self.decision())
        self.assertEqual((again["probe"], again["reviewed_round_id"]),
                         ("matched.py", self.round_id))
        self.assertEqual(again["launched_jobs"], 0)
        self.assertFalse(again["production_promotion"])

    def test_scope_judge_and_round_mismatch_fail_closed(self):
        self.add_round()
        owner = self.decision()
        self.assertEqual(self.plan(owner, judge="1" * 64)["probe"], "stock.py")
        changed = {**self.assessment, "scope_sha256": "2" * 64}
        self.assertEqual(self.plan(owner, assessment=changed)["probe"], "stock.py")
        self.assertEqual(self.plan(self.decision(scope_sha256="4" * 64))["probe"], "stock.py")
        self.assertEqual(self.plan(self.decision(round_id="3" * 64))["probe"], "stock.py")
        self.assertEqual(self.plan(self.decision(round_sha256="5" * 64))["probe"], "stock.py")

    def test_tampered_history_row_and_payload_fail_closed(self):
        self.add_round()
        owner = self.decision()
        self.assertEqual(self.plan(owner)["probe"], "matched.py")
        original = self.round_record(self.candidate_sha)
        tampered = {**original, "candidate_sha256": "6" * 64}
        cases = (("wrong column baseline", "7" * 64, json.dumps(original)),
                 ("wrong payload candidate", self.baseline_sha, json.dumps(tampered)),
                 ("corrupt payload", self.baseline_sha, "{invalid"),
                 ("changed full record", self.baseline_sha,
                  json.dumps({**original, "extra": "unreviewed"})))
        for label, baseline_sha, payload in cases:
            with self.subTest(label=label):
                db = sqlite3.connect(self.state / "forward-rounds.sqlite3")
                db.execute("UPDATE rounds SET baseline=?,payload=? WHERE id=?",
                           (baseline_sha, payload, self.round_id))
                db.commit()
                db.close()
                result = self.plan(owner)
                self.assertEqual((result["probe"], result["review_status"]),
                                 ("stock.py", "round_not_admitted"))

    def test_unreadable_history_returns_to_stock(self):
        self.state.mkdir()
        (self.state / "forward-rounds.sqlite3").write_bytes(b"not SQLite")
        result = self.plan(self.decision())
        self.assertEqual((result["recipe"], result["review_status"]), ("stock_forward", "history_unreadable"))

    def test_reviewed_cli_requires_explicit_mode_for_owner_decision(self):
        parser = argparse.ArgumentParser()
        forward_loop.add_arguments(parser)
        owner = self.decision()
        args = parser.parse_args([str(self.baseline), "--state-dir", str(self.state),
                                  "--owner-decision", str(owner)])
        with self.assertRaisesRegex(ValueError, "requires --reviewed-diagnostic"):
            forward_loop.execute(args)
        self.add_round()
        args = parser.parse_args([str(self.baseline), "--state-dir", str(self.state),
                                  "--reviewed-diagnostic", "--owner-decision", str(owner)])
        with patch.object(forward_loop.forward_candidate, "load_profile", return_value=self.profile), \
                patch.object(forward_loop.forward_candidate, "decide", return_value=self.assessment), \
                patch.object(forward_loop, "_implementation", return_value=self.judge):
            self.assertEqual(forward_loop.execute(args)["reviewed_round_id"], self.round_id)

    def test_known_good_baseline_stays_stock(self):
        self.add_round()
        good = {**self.assessment, "decision": "keep_default"}
        result = self.plan(self.decision(), assessment=good)
        self.assertEqual((result["probe"], result["review_status"]), ("stock.py", "stock_baseline"))

    def test_malformed_owner_decision_raises_clear_error(self):
        for content in ('{"schema_version":1,"schema_version":1}',
                        '{"schema_version":1}', '{"action":NaN}'):
            with self.subTest(content=content):
                path = self.root / "bad.json"
                path.write_text(content)
                with self.assertRaisesRegex(ValueError, "invalid owner decision"):
                    self.plan(path)
        with self.assertRaisesRegex(ValueError, "invalid owner decision"):
            self.plan(self.decision(evidence_sha256="not-a-hash"))


if __name__ == "__main__":
    unittest.main()
