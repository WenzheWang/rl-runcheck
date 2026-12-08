"""Exercise explicit admission and replay history with synthetic identities."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rl_fault_proxy import cli, diagnostic_evidence, forward_candidate, forward_loop
from rl_fault_proxy.contracts import ContractError, canonical_hash


def digest(label):
    return hashlib.sha256(label.encode()).hexdigest()


def profile_data():
    return {
        "schema_version": 1,
        "scope": "real verl CUDA IPC value+scale named-buffer transport; BF16 materialization",
        "runtime": {"device": "synthetic device", "torch": "test torch",
                    "transformers": "test transformers", "vllm": "test vllm"},
        "checkpoint_manifest": {"config.json": digest("config"), "model.safetensors": digest("weights")},
        "base_script_sha256": digest("base"),
        "stock_script_sha256": digest("stock"),
        "matched_script_sha256": digest("matched"),
        "operator_source_sha256": {"example_operator.py": digest("operator")},
        "paged_config": {"block_size": 4, "cache_strides": [32, 16, 8, 2, 1],
                         "fa_version": 3, "num_splits": 2, "scale": 0.5},
        "stock_probe": "stock_probe.py",
        "matched_probe": "matched_probe.py",
    }


def stock_receipt(profile):
    rows = []
    for label, epoch in (("baseline", 0), ("repeat", 0), ("updated", 1)):
        rows.append({
            "label": label, "epoch": epoch,
            "sender_payload": {"axis": 1, "group": 32, "value_format": "E4M3FN", "scale_format": "E8M0"},
            "receiver": {},
            "actor_original_bf16_raw_teacher_forced": [-1.0] * 8,
            "actor_sender_decoded_raw_teacher_forced": [-1.0] * 8,
            "actor_sender_decoded_on_rollout_decode": [-1.0] * 8,
            "rollout_raw_prefill_teacher_forced": [-1.25] * 8,
            "rollout_decode": {"token_ids": list(range(20, 28)), "raw_selected_logprobs": [-1.25] * 8},
        })
    return {
        "schema": 1, "scope": profile["scope"], "runtime": deepcopy(profile["runtime"]),
        "checkpoint_manifest": deepcopy(profile["checkpoint_manifest"]),
        "script_sha256": profile["stock_script_sha256"],
        "base_script_sha256": profile["base_script_sha256"],
        "prompt_token_ids": [1, 3], "response_token_ids": list(range(10, 18)), "epochs": rows,
    }


def matched_receipt(stock, stock_sha, profile):
    receipt = deepcopy(stock)
    receipt["script_sha256"] = profile["matched_script_sha256"]
    receipt["stock_digest_comparison"] = {"stock_report_sha256": stock_sha}
    receipt["underlying_ipc_report_sha256"] = digest("synthetic underlying report")
    calls = []
    selected = hashlib.sha256(struct.pack("<8f", *([-1.0] * 8))).hexdigest()
    for row in receipt["epochs"]:
        row["rollout_raw_prefill_teacher_forced"] = [-1.0] * 8
        row["rollout_decode"]["raw_selected_logprobs"] = [-1.0] * 8
        for tokens in (receipt["response_token_ids"], receipt["response_token_ids"],
                       row["rollout_decode"]["token_ids"]):
            input_tokens = json.dumps(receipt["prompt_token_ids"] + tokens) + "\n"
            calls.append({"prefix_length": 2, "response_length": 8,
                          "input_sha256": digest(input_tokens), "selected_sha256": selected})
    receipt["matched_forward"] = {
        "kind": "archived_qwen2_shared_forward_on_fresh_hf_actor",
        "operator_source_sha256": deepcopy(profile["operator_source_sha256"]),
        "paged_config": deepcopy(profile["paged_config"]),
        "actor_model": "HF AutoModelForCausalLM, own checkpoint and sender-decoded master",
        "scorer": "archived native_score, vLLM BI log_softmax and gather",
        "optimizer_path": "stock unpatched HF forward and controlled SGD step",
        "batch_invariant": True,
        "fresh_actor_forward_calls": calls,
    }
    return receipt


def healthy_transport(receipt):
    # Transport readback is independently tested. Here we exercise the actual
    # numeric comparator and the forward decision against synthetic lineage.
    from rl_fault_proxy.worker_readback import _compare_scores

    epochs = []
    for row in receipt["epochs"]:
        epochs.append({"tracks": {
            "quantized_fixed_prefill": _compare_scores(
                row["actor_sender_decoded_raw_teacher_forced"], row["rollout_raw_prefill_teacher_forced"], True),
            "quantized_greedy_decode": _compare_scores(
                row["actor_sender_decoded_on_rollout_decode"], row["rollout_decode"]["raw_selected_logprobs"], True),
        }})
    return {"status": "healthy", "numeric_parity_status": "observed", "numeric_parity": {"epochs": epochs}}


class AdmissionProfileTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.profile = profile_data()
        self.stock = stock_receipt(self.profile)
        self.stock_path = self.write("stock.json", self.stock)
        self.stock_sha = hashlib.sha256(self.stock_path.read_bytes()).hexdigest()
        self.matched = matched_receipt(self.stock, self.stock_sha, self.profile)
        self.state = self.root / "state"

    def write(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_missing_or_foreign_profile_does_not_admit_evidence(self):
        wrong_profile = deepcopy(self.profile)
        wrong_profile["runtime"]["torch"] = "different runtime"
        receipt = {**self.stock, "admission_profile": self.profile}
        with patch.object(forward_candidate, "inspect") as inspect:
            for profile in (None, wrong_profile):
                result = forward_candidate.decide(receipt, self.stock_sha, profile=profile)
                self.assertEqual(result["next_action"], "use_original_workflow")
                self.assertIsNone(result["scope_sha256"])
            inspect.assert_not_called()
        self.assertIsNone(forward_loop.plan_next(self.stock_path, self.state)["probe"])
        self.assertEqual(diagnostic_evidence.worker_evidence(self.stock_path)["check_status"], "unsupported")

    def test_invalid_profile_cannot_write_history(self):
        invalid_values = (
            ("schema_version", True), ("scope", "unrecognized"), ("stock_script_sha256", "A" * 64),
            ("runtime", {**self.profile["runtime"], "other": "extra"}), ("operator_source_sha256", {}),
            ("operator_source_sha256", {"../outside.py": digest("operator")}), ("stock_probe", "../probe"),
            ("paged_config", {**self.profile["paged_config"], "num_splits": True}),
            ("paged_config", {**self.profile["paged_config"], "scale": float("inf")}),
            ("unknown_field", "extra"),
        )
        for key, value in invalid_values:
            with self.subTest(key=key), self.assertRaises(ContractError):
                forward_loop.run_round(self.stock_path, self.state, profile={**self.profile, key: value})
        duplicate = self.root / "duplicate.json"
        duplicate.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
        with self.assertRaisesRegex(ContractError, "duplicate"):
            forward_loop.run_round(self.stock_path, self.state, profile=duplicate)
        self.assertFalse(self.state.exists())

    @patch.object(forward_candidate, "inspect", side_effect=healthy_transport)
    def test_canonical_profile_binds_adoption_and_replay(self, _inspect):
        profile_path = self.write("profile.json", self.profile)
        alternate_path = self.write("reordered.json", dict(reversed(list(self.profile.items()))))
        matched_path = self.write("matched.json", self.matched)
        plan = forward_loop.plan_next(self.stock_path, self.state, profile=profile_path)
        self.assertEqual(plan["probe"], self.profile["stock_probe"])
        result = forward_loop.run_round(self.stock_path, self.state, candidate_path=matched_path, profile=profile_path)
        accepted = result["round"]
        self.assertEqual(accepted["selected_for_this_case"], "matched_forward")
        self.assertEqual(accepted["assessment"]["candidate_metrics"]["tokens"], 48)
        self.assertEqual(accepted["assessment"]["evidence"]["profile_sha256"], canonical_hash(self.profile))
        replay = forward_loop.run_round(self.stock_path, self.state, profile=alternate_path)
        self.assertTrue(replay["reused_decision"])
        self.assertEqual(replay["round"]["id"], accepted["id"])
        plan = forward_loop.plan_next(self.stock_path, self.state, profile=alternate_path)
        self.assertEqual(plan["probe"], self.profile["matched_probe"])
        self.assertEqual(plan["inherited_from_round"], accepted["id"])

        revised = deepcopy(self.profile)
        revised["operator_source_sha256"]["example_operator.py"] = digest("new operator")
        plan = forward_loop.plan_next(self.stock_path, self.state, profile=revised)
        self.assertEqual(plan["probe"], revised["stock_probe"])
        self.assertIsNone(plan["inherited_from_round"])
        new = forward_loop.run_round(self.stock_path, self.state, profile=revised)
        self.assertFalse(new["reused_decision"])
        self.assertNotEqual(new["round"]["scope_sha256"], accepted["scope_sha256"])
        self.assertNotEqual(new["round"]["judge_sha256"], accepted["judge_sha256"])
        no_profile = forward_loop.run_round(self.stock_path, self.state)
        self.assertFalse(no_profile["reused_decision"])
        self.assertEqual(no_profile["round"]["assessment"]["decision"], "inspect_evidence")

    @patch.object(forward_candidate, "inspect", side_effect=healthy_transport)
    def test_reviewed_selection_reuses_real_round_and_honors_current_revocation(self, _inspect):
        matched_path = self.write("matched.json", self.matched)
        record = forward_loop.run_round(
            self.stock_path, self.state, candidate_path=matched_path, profile=self.profile,
        )["round"]
        self.assertEqual(record["selected_for_this_case"], "matched_forward")
        self.assertEqual(forward_loop.plan_reviewed(self.stock_path, self.state, profile=self.profile)["recipe"],
                         "stock_forward")
        decision = {
            "schema_version": 1, "action": "approve", "scope_sha256": record["scope_sha256"],
            "judge_sha256": record["judge_sha256"], "round_id": record["id"],
            "round_sha256": canonical_hash(record), "evidence_ref": "synthetic review",
            "evidence_sha256": digest("synthetic independent evidence"),
        }
        owner_path = self.write("current-owner-decision.json", decision)
        result = forward_loop.plan_reviewed(
            self.stock_path, self.state, owner_decision=owner_path, profile=self.profile,
        )
        self.assertEqual((result["recipe"], result["reviewed_round_id"]), ("matched_forward", record["id"]))
        self.write(owner_path.name, {**decision, "action": "revoke"})
        result = forward_loop.plan_reviewed(
            self.stock_path, self.state, owner_decision=owner_path, profile=self.profile,
        )
        self.assertEqual((result["recipe"], result["review_status"]), ("stock_forward", "revoked"))
        self.assertFalse(result["production_promotion"])

    @patch.object(forward_candidate, "inspect", side_effect=healthy_transport)
    def test_candidate_must_match_admitted_source_and_fresh_token_evidence(self, inspect):
        receipt = deepcopy(self.matched)
        receipt["matched_forward"]["paged_config"]["num_splits"] = True
        result = forward_candidate.decide(self.stock, self.stock_sha, receipt, profile=self.profile)
        self.assertEqual(result["decision"], "inspect_evidence")
        self.assertIn("operator_source_sha256_or_paged_config", result["reason"])
        inspect.assert_called_once_with(self.stock)

        receipt = deepcopy(self.matched)
        receipt["matched_forward"]["fresh_actor_forward_calls"][0]["input_sha256"] = digest("foreign input")
        result = forward_candidate.decide(self.stock, self.stock_sha, receipt, profile=self.profile)
        self.assertEqual(result["decision"], "inspect_evidence")
        self.assertIn("fresh_actor_forward_calls", result["reason"])

    @patch.object(forward_candidate, "inspect", side_effect=healthy_transport)
    def test_both_clis_accept_explicit_profile(self, _inspect):
        profile_path = self.write("profile.json", self.profile)
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(cli.main([
                "rsi-forward", str(self.stock_path), "--state-dir", str(self.state),
                "--profile", str(profile_path), "--next-recipe",
            ]), 0)
        self.assertEqual(json.loads(output.getvalue())["probe"], self.profile["stock_probe"])

        output = StringIO()
        with patch("sys.argv", ["diagnostic_evidence", "worker", str(self.stock_path),
                                "--profile", str(profile_path)]), redirect_stdout(output):
            diagnostic_evidence.main()
        report = json.loads(output.getvalue())
        self.assertEqual(report["source_sha256"]["profile"], canonical_hash(self.profile))
        self.assertEqual(report["next_action"]["kind"], "request_matched_replay")

        invalid = self.write("invalid.json", {})
        with redirect_stderr(StringIO()):
            self.assertEqual(cli.main([
                "rsi-forward", str(self.stock_path), "--state-dir", str(self.state),
                "--profile", str(invalid),
            ]), 2)
        self.assertFalse(self.state.exists())
