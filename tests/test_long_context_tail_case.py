# SPDX-License-Identifier: Apache-2.0
"""Contract checks for the dependency-free long-context example."""

import copy
import importlib.util
from pathlib import Path
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "examples/long-context-tail/check.py"
SPEC = importlib.util.spec_from_file_location("long_context_tail_case", SCRIPT)
case = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(case)


class LongContextTailCaseTest(unittest.TestCase):
    def setUp(self):
        self.good = case.fixture("healthy")

    def rejected(self, receipt):
        with self.assertRaises(ValueError):
            case.check(receipt)

    def test_paired_tail_failure_despite_small_mean(self):
        result = case.paired_check(self.good, case.fixture("fault"))
        good, bad = result["healthy"], result["fault"]
        self.assertEqual((good["status"], bad["status"]), ("pass", "fail"))
        self.assertEqual(bad["valid_response_tokens"], 4096)
        self.assertLess(bad["mean_abs_logprob"], bad["limits"]["mean_abs_logprob"])
        self.assertGreater(bad["max_abs_logprob"], bad["limits"]["max_abs_logprob"])
        self.assertEqual(bad["first_max_violation_position"], 4095)
        self.assertEqual(bad["tail_max_violation_position"], 4095)
        self.assertEqual([b["valid_tokens"] for b in bad["buckets"]], [1024] * 4)
        self.assertGreater(bad["buckets"][-1]["max_abs_logprob"],
                           bad["buckets"][0]["max_abs_logprob"])

    def test_rejects_missing_duplicate_masked_and_mismatched_scores(self):
        mutations = []
        missing = copy.deepcopy(self.good)
        missing["rollout_scores"].pop()
        mutations.append(missing)
        duplicate = copy.deepcopy(self.good)
        duplicate["rollout_scores"].append(duplicate["rollout_scores"][0].copy())
        mutations.append(duplicate)
        masked = copy.deepcopy(self.good)
        masked["rollout_scores"][0]["position"] = 4096
        mutations.append(masked)
        token = copy.deepcopy(self.good)
        token["train_shards"][0]["scores"][0]["token_id"] += 1
        mutations.append(token)
        tp = copy.deepcopy(self.good)
        tp["train_shards"][1]["scores"][0]["logprob"] += 0.1
        mutations.append(tp)
        cp = copy.deepcopy(self.good)
        cp["train_shards"][0]["scores"][0]["position"] = 1
        mutations.append(cp)
        for index, receipt in enumerate(mutations):
            with self.subTest(kind=index):
                self.rejected(receipt)

    def test_rejects_changed_pair_inputs_and_extra_tail_change(self):
        fault = case.fixture("fault")
        fault["response_token_ids"][4095] += 1
        with self.assertRaises(ValueError):
            case.paired_check(self.good, fault)
        fault = case.fixture("fault")
        fault["rollout_scores"][0]["logprob"] += 0.1
        with self.assertRaises(ValueError):
            case.paired_check(self.good, fault)

    def test_rejects_padding_or_ownership_changes(self):
        padding = copy.deepcopy(self.good)
        padding["response_valid_mask"][4096] = True
        self.rejected(padding)
        owners = copy.deepcopy(self.good)
        owners["cp_owner_by_response_index"][0] = 1
        self.rejected(owners)

    def test_malformed_train_shard_is_evidence_error(self):
        self.good["train_shards"][0] = []
        with self.assertRaisesRegex(ValueError, "train shard must be an object"):
            case.check(self.good)


if __name__ == "__main__":
    unittest.main()
