import json
from pathlib import Path
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.resumed_update import audit


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "a800-resume-update"


def receipt(algorithm="grpo"):
    return json.loads((EXAMPLES / f"{algorithm}.json").read_text(encoding="utf-8"))


class ResumedUpdateTests(unittest.TestCase):
    def test_a800_grpo_and_ppo(self):
        for mode, tokens in (("grpo", {"actor": 6744}), ("ppo", {"actor": 3909, "critic": 3909})):
            with self.subTest(mode=mode):
                stage, kind, _, summary = audit(receipt(mode))
                self.assertEqual((stage, kind), (None, None))
                self.assertEqual(summary["step"], 51)
                self.assertEqual(summary["trajectories"], 32)
                self.assertEqual(summary["active_tokens"], tokens)

    def test_known_worker_duplicate_is_a_failure_even_at_the_same_row_count(self):
        value = receipt()
        rows = value["worker"]["actor"][0]["rows"]
        other = next(i for i, row in enumerate(rows) if row != rows[0])
        rows[other] = rows[0]
        self.assertEqual(audit(value)[:2], ("worker_loss", "failed_check"))

    def test_truncated_worker_evidence_is_incomplete(self):
        value = receipt()
        value["worker"]["actor"][-1]["rows"].pop()
        self.assertEqual(audit(value)[:2], ("worker_loss", "missing_evidence"))

    def test_ppo_roles_must_receive_same_input_for_shared_id(self):
        value = receipt("ppo")
        value["dispatch"]["critic"][0]["trajectory"] = "different-trajectory"
        self.assertEqual(audit(value)[:2], ("dispatch", "failed_check"))

    def test_same_step_requires_the_planned_checkpoint(self):
        value = receipt()
        value["restore"]["checkpoint_id"] = "different-checkpoint"
        self.assertEqual(audit(value)[:2], ("restore", "failed_check"))
        del value["restore"]["checkpoint_id"]
        self.assertEqual(audit(value)[:2], ("restore", "missing_evidence"))

    def test_commit_mask_counts_independent_of_dispatched_and_worker_counts(self):
        value = receipt()
        row = value["dispatch"]["actor"][0]
        original_tokens = row["active_tokens"]
        matching = [item for batch in value["worker"]["actor"] for item in batch["rows"]
                    if all(item[key] == row[key] for key in ("trajectory", "mask", "active_tokens", "fields"))]
        row["active_tokens"] += 1
        matching[0]["active_tokens"] = original_tokens + 1
        for batch in value["worker"]["actor"]:
            batch["denominator"] += 1
        self.assertEqual(audit(value)[:2], ("commit", "failed_check"))

    def test_loss_data_and_sampled_optimizer_are_independent_checks(self):
        value = receipt("ppo")
        value["worker"]["critic"][0]["rows"][0]["fields"]["returns"] = "wrong-returns"
        self.assertEqual(audit(value)[:2], ("worker_loss", "failed_check"))
        value = receipt("ppo")
        value["optimizer"]["critic"]["steps_after"][0] = 50
        self.assertEqual(audit(value)[:2], ("optimizer", "failed_check"))

    def test_invalid_integer_does_not_count_as_policy(self):
        value = receipt()
        value["rollout"][0]["policy_start"] = True
        with self.assertRaises(ContractError):
            audit(value)
