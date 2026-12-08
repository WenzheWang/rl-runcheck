"""Offline contract checks for read-only upstream movement discovery."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rl_fault_proxy import upstreams
from rl_fault_proxy.migration import MigrationError


A = "a" * 40
B = "b" * 40


def lock(pin=A):
    return {"schema_version": 1, "upstreams": [{
        "id": "verl", "url": "https://github.com/verl-project/verl.git",
        "branch": "refs/heads/main", "pin": pin, "pin_kind": "tracking",
        "smoke": ["recheck rollout metric import", "compare worker API"],
    }]}


class UpstreamTests(unittest.TestCase):
    def test_offline_same_changed_unpinned_and_missing(self):
        same = upstreams.discover(lock(), {"observed": {"verl": A}})["results"][0]
        self.assertEqual(same["status"], "same")
        self.assertEqual(same["affected_smoke"], [])
        changed = upstreams.discover(lock(), {"observed": {"verl": B}})["results"][0]
        self.assertEqual(changed["status"], "changed")
        self.assertEqual(len(changed["affected_smoke"]), 2)
        self.assertEqual(changed["observation_source"], "provided_unverified")
        self.assertFalse(upstreams.discover(lock(), {"observed": {"verl": B}})["updates_applied"])
        self.assertEqual(upstreams.discover(lock(None), {"observed": {"verl": B}})["results"][0]["status"], "unpinned")
        self.assertEqual(upstreams.discover(lock(), {"observed": {}})["results"][0]["status"], "unknown_observation")

    def test_remote_unreachable_is_distinct_from_unpinned(self):
        with patch.object(upstreams, "_remote_head", return_value=(None, "remote_unreachable_or_branch_absent")), \
                patch.object(upstreams, "_github_rest_head", return_value=(None, "github_rest_unreachable")):
            row = upstreams.discover(lock(None))["results"][0]
        self.assertEqual(row["status"], "unreachable")
        self.assertIn("remote_unreachable_or_branch_absent", row["error"])
        self.assertTrue(row["baseline_approval_required"])

    def test_github_rest_fallback_keeps_source_and_movement(self):
        with patch.object(upstreams, "_remote_head", return_value=(None, "git_unavailable_or_timed_out")), \
                patch.object(upstreams, "_github_rest_head", return_value=(B, None)) as rest:
            row = upstreams.discover(lock())["results"][0]
        rest.assert_called_once_with("https://github.com/verl-project/verl.git", "refs/heads/main")
        self.assertEqual(row["observation_source"], "github_public_rest")
        self.assertEqual(row["status"], "changed")
        self.assertFalse(row["baseline_approval_required"])

    def test_unpinned_gitcode_first_observation_never_approves_baseline(self):
        value = lock(None)
        value["upstreams"][0]["url"] = "https://gitcode.com/Ascend/FSDPTurbo.git"
        with patch.object(upstreams, "_remote_head", return_value=(B, None)), \
                patch.object(upstreams, "_github_rest_head", side_effect=AssertionError("GitCode REST called")):
            row = upstreams.discover(value)["results"][0]
        self.assertEqual(row["status"], "unpinned")
        self.assertTrue(row["baseline_approval_required"])
        self.assertEqual(row["observed_commit"], B)
        self.assertEqual(row["affected_smoke"], [])

    def test_rest_rejects_unexpected_branch_and_sha(self):
        class Response:
            def __init__(self, payload):
                self.payload = json.dumps(payload).encode()
            def __enter__(self):
                return self
            def __exit__(self, *_):
                return False
            def read(self, _):
                return self.payload

        class Opener:
            def __init__(self, payload):
                self.payload = payload
            def open(self, request, timeout):
                self_request_urls.append(request.full_url)
                assert timeout == 8
                return Response(self.payload)

        self_request_urls = []
        for payload, expected in (({"name": "other", "commit": {"sha": B}}, "github_rest_unexpected_branch"),
                                  ({"name": "main", "commit": {"sha": "bad"}}, "github_rest_invalid_sha")):
            with patch.object(upstreams, "build_opener", return_value=Opener(payload)):
                self.assertEqual(upstreams._github_rest_head("https://github.com/verl-project/verl.git", "refs/heads/main"),
                                 (None, expected))
        self.assertEqual(self_request_urls,
                         ["https://api.github.com/repos/verl-project/verl/branches/main"] * 2)

    def test_exact_ref_and_safe_host_are_required(self):
        for branch in ("main", "refs/tags/v1", "refs/heads/../main", "refs/heads/a//b"):
            value = lock()
            value["upstreams"][0]["branch"] = branch
            with self.assertRaises(MigrationError):
                upstreams.validate_lock(value)
        for url in ("http://github.com/a/b", "https://x.github.com/a/b", "https://user:secret@github.com/a/b",
                    "https://github.com/a/b?x=1", "https://github.com/a/../b"):
            value = lock()
            value["upstreams"][0]["url"] = url
            with self.assertRaises(MigrationError):
                upstreams.validate_lock(value)

    def test_bad_observed_and_duplicate_ids_rejected(self):
        for value in ({"observed": {"verl": "not-a-sha"}}, {"observed": {"other": A}}, {"other": {"verl": A}}):
            with self.assertRaises(MigrationError):
                upstreams.discover(lock(), value)
        value = lock()
        value["upstreams"].append(dict(value["upstreams"][0]))
        with self.assertRaises(MigrationError):
            upstreams.validate_lock(value)

    def test_cli_offline_does_not_contact_remote_or_write_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "lock.json"
            observed = root / "observed.json"
            path.write_text(json.dumps(lock()))
            observed.write_text(json.dumps({"observed": {"verl": B}}))
            before = path.read_bytes()
            output = io.StringIO()
            with patch.object(upstreams, "_remote_head", side_effect=AssertionError("git called")), \
                    patch.object(upstreams, "_github_rest_head", side_effect=AssertionError("REST called")), \
                    contextlib.redirect_stdout(output):
                self.assertEqual(upstreams.main([str(path), "--observed", str(observed)]), 0)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(json.loads(output.getvalue())["results"][0]["status"], "changed")


if __name__ == "__main__":
    unittest.main()
