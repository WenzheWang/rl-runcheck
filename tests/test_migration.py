"""Static migration evidence checks using temporary repositories and source files."""

import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from rl_fault_proxy import migration


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "config", "user.email", "test@example.invalid"], check=True)
        (self.repo / "api.py").write_text("def forward(x, scale=1):\n    return x * scale\n")
        subprocess.run(["git", "-C", str(self.repo), "add", "api.py"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-qm", "base"], check=True)

    def spec(self, model_id="model-a"):
        return {"model": {"id": model_id, "revision": "rev-1", "config_sha256": "config-a",
                          "tokenizer_sha256": "token-a", "recipe_sha256": "recipe-a"},
                "components": [{"name": "private-stack", "role": "runtime", "distribution": "no-such-private-distribution-xyz",
                                "git_checkout": str(self.repo),
                                "source": [{"path": "api.py", "symbols": ["forward"]}]}]}

    def test_capture_missing_distribution_and_dirty_tracked_source(self):
        with patch.object(migration.importlib.metadata, "version", side_effect=migration.importlib.metadata.PackageNotFoundError):
            before = migration.capture(self.spec())
        self.assertEqual(before["components"][0]["distribution"]["status"], "missing")
        self.assertFalse(before["components"][0]["git"]["dirty_tracked"])
        self.assertEqual(before["components"][0]["source"][0]["symbols"][0]["signature"]["parameters"][1]["default"], "1")
        (self.repo / "api.py").write_text("def forward(x, scale=1):\n    return x + scale\n")
        after = migration.capture(self.spec())
        self.assertTrue(after["components"][0]["git"]["dirty_tracked"])
        result = migration.diff(before, after)
        self.assertEqual(result["changes"]["components"][0]["interfaces"][0]["status"], "same_signature_implementation_changed")
        self.assertEqual(result["release_gate"]["status"], "blocked_pending_behavioral_validation")

    def test_same_version_new_api_is_incompatible(self):
        with patch.object(migration.importlib.metadata, "version", return_value="1.0"):
            before = migration.capture(self.spec())
            (self.repo / "api.py").write_text("def forward(x, *, scale=1):\n    return x * scale\n")
            after = migration.capture(self.spec())
        result = migration.diff(before, after)
        component = result["changes"]["components"][0]
        self.assertIsNone(component["package"])
        self.assertEqual(component["interfaces"][0]["status"], "incompatible_signature")
        self.assertEqual(result["earliest_affected_layer"], "environment_api")
        self.assertEqual(result["earliest_required_probe"], "environment_api")

    def test_wrong_model_and_missing_abi_are_distinct(self):
        before = migration.capture(self.spec())
        after = migration.capture(self.spec("model-b"))
        result = migration.diff(before, after)
        self.assertIn("id", result["changes"]["model"])
        self.assertEqual(result["earliest_affected_layer"], "model_token_forward")
        self.assertEqual(result["earliest_required_probe"], "environment_api")
        self.assertTrue(any("model.abi_fingerprint undeclared" in item for item in result["missing_evidence"]))
        self.assertIn("Complete missing", result["bridge_advice"])

    def test_added_removed_symbols_and_unchanged_gate(self):
        spec = self.spec()
        spec["components"][0]["source"][0]["symbols"] = ["forward", "new_api"]
        before = migration.capture(spec)
        (self.repo / "api.py").write_text("def new_api(x):\n    return x\n")
        after = migration.capture(spec)
        states = {item["symbol"]: item["status"] for item in migration.diff(before, after)["changes"]["components"][0]["interfaces"]}
        self.assertEqual(states, {"forward": "removed", "new_api": "added"})
        unchanged = migration.diff(before, before)
        self.assertIsNone(unchanged["earliest_affected_layer"])
        self.assertEqual(unchanged["earliest_required_probe"], "environment_api")
        self.assertEqual(unchanged["release_gate"]["status"], "blocked_pending_behavioral_validation")

    def test_selection_and_parse_failures_are_not_api_removal(self):
        before = migration.capture(self.spec())
        selected = self.spec()
        selected["components"][0]["source"][0]["symbols"] = []
        selection_diff = migration.diff(before, migration.capture(selected))
        self.assertEqual(selection_diff["changes"]["components"][0]["interfaces"][0]["status"],
                         "selection_changed")
        (self.repo / "api.py").write_text("def forward(:\n")
        parse_diff = migration.diff(before, migration.capture(self.spec()))
        self.assertEqual(parse_diff["changes"]["components"][0]["source"][0]["status"],
                         "evidence_changed")
        self.assertNotIn("removed", {entry["status"] for entry in parse_diff["changes"]["components"][0]["interfaces"]})

    def test_changed_other_function_or_comment_is_not_selected_implementation(self):
        before = migration.capture(self.spec())
        (self.repo / "api.py").write_text("# changed comment\ndef forward(x, scale=1):\n    return x * scale\n\ndef helper():\n    return 2\n")
        result = migration.diff(before, migration.capture(self.spec()))
        component = result["changes"]["components"][0]
        self.assertEqual(component["source"][0]["status"], "changed_outside_selected_symbols")
        self.assertEqual(component["interfaces"], [])

    def test_same_commit_and_source_under_other_checkout_or_ref_are_not_code_changes(self):
        subprocess.run(["git", "-C", str(self.repo), "tag", "v1"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "tag", "alias"], check=True)
        first = self.spec()
        first["components"][0]["git_ref"] = "refs/tags/v1"
        before = migration.capture(first)
        second_repo = self.root / "copy"
        shutil.copytree(self.repo, second_repo)
        second = self.spec()
        second["components"][0]["git_checkout"] = str(second_repo)
        second["components"][0]["git_ref"] = "refs/tags/alias"
        after = migration.capture(second)
        self.assertEqual(migration.diff(before, after)["changes"]["components"], [])

    def test_exact_dependency_pins_from_two_refs_and_unknown_lines(self):
        (self.repo / "requirements.txt").write_text("Torch==2.1\n-r constraints.txt\n")
        subprocess.run(["git", "-C", str(self.repo), "add", "requirements.txt"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-qm", "deps1"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "tag", "deps1"], check=True)
        (self.repo / "requirements.txt").write_text("torch==2.2\nnumpy==1.26\n-r constraints.txt\n")
        subprocess.run(["git", "-C", str(self.repo), "add", "requirements.txt"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-qm", "deps2"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "tag", "deps2"], check=True)
        spec = self.spec()
        spec["components"][0]["dependency_files"] = ["requirements.txt"]
        spec["components"][0]["git_ref"] = "refs/tags/deps1"
        before = migration.capture(spec)
        spec["components"][0]["git_ref"] = "refs/tags/deps2"
        after = migration.capture(spec)
        pins = migration.diff(before, after)["changes"]["components"][0]["dependencies"][0]["pins"]
        self.assertEqual({pin["name"]: pin["status"] for pin in pins},
                         {"torch": "changed", "numpy": "presence_unknown"})
        self.assertEqual(before["components"][0]["distribution"]["scope"], "capture_interpreter")
        unselected = self.spec()
        self.assertEqual(migration.diff(before, migration.capture(unselected))["changes"]["components"][0]["dependencies"][0]["status"],
                         "selection_changed")

    def test_ambiguous_definition_and_signature_review(self):
        (self.repo / "api.py").write_text("def forward(x):\n    return x\ndef forward(x):\n    return x + 1\n")
        snapshot = migration.capture(self.spec())
        self.assertEqual(snapshot["components"][0]["source"][0]["symbols"][0]["status"], "ambiguous")
        old = {"async": False, "parameters": [{"name": "x", "kind": "positional_only", "default": None}], "returns": None}
        new = {"async": False, "parameters": [{"name": "y", "kind": "positional_or_keyword", "default": None}], "returns": None}
        self.assertEqual(migration._signature_change(old, new), "signature_review")
        old["parameters"][0] = {"name": "self", "kind": "positional_or_keyword", "default": None}
        new["parameters"][0] = {"name": "instance", "kind": "positional_or_keyword", "default": None}
        self.assertEqual(migration._signature_change(old, new, method=True), "signature_review")

    def test_keyword_only_relaxation_does_not_break_old_calls(self):
        (self.repo / "api.py").write_text("def forward(*, x):\n    return x\n")
        before = migration.capture(self.spec())
        (self.repo / "api.py").write_text("def forward(x):\n    return x\n")
        result = migration.diff(before, migration.capture(self.spec()))
        self.assertEqual(result["changes"]["components"][0]["interfaces"][0]["status"], "signature_review")

    def test_rejects_traversal_and_symlink_escape(self):
        spec = self.spec()
        spec["components"][0]["source"][0]["path"] = "../secret.py"
        with self.assertRaises(migration.MigrationError):
            migration.capture(spec)
        (self.root / "secret.py").write_text("def forward(x): return x\n")
        (self.repo / "escape.py").symlink_to(self.root / "secret.py")
        spec["components"][0]["source"][0]["path"] = "escape.py"
        with self.assertRaises(migration.MigrationError):
            migration.capture(spec)

    def test_two_cached_tags_without_checkout_and_ref_safety(self):
        subprocess.run(["git", "-C", str(self.repo), "tag", "v1"], check=True)
        (self.repo / "api.py").write_text("def forward(x, *, scale=1):\n    return x * scale\n")
        subprocess.run(["git", "-C", str(self.repo), "add", "api.py"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-qm", "v2"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "tag", "v2"], check=True)
        spec = self.spec()
        spec["components"][0]["git_ref"] = "refs/tags/v1"
        before = migration.capture(spec)
        spec["components"][0]["git_ref"] = "refs/tags/v2"
        after = migration.capture(spec)
        self.assertIsNone(before["components"][0]["git"]["dirty_tracked"])
        self.assertEqual(before["components"][0]["git"]["head"], after["components"][0]["git"]["head"])
        self.assertNotEqual(before["components"][0]["git"]["revision"], after["components"][0]["git"]["revision"])
        self.assertEqual(migration.diff(before, after)["changes"]["components"][0]["interfaces"][0]["status"],
                         "incompatible_signature")
        spec["components"][0]["git_ref"] = "--exec=evil"
        with self.assertRaises(migration.MigrationError):
            migration.capture(spec)

    def test_cli_json_capture_and_diff(self):
        spec_path = self.root / "spec.json"
        spec_path.write_text(json.dumps(self.spec()))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(migration.main(["capture", str(spec_path)]), 0)
        snapshot = json.loads(output.getvalue())
        before_path = self.root / "before.json"
        before_path.write_text(json.dumps(snapshot))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(migration.main(["diff", str(before_path), str(before_path)]), 0)
        self.assertEqual(json.loads(output.getvalue())["kind"], "diff")


if __name__ == "__main__":
    unittest.main()
