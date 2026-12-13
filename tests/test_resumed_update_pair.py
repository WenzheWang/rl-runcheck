from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.diagnostic_evidence import render_text, resumed_update_evidence
from rl_fault_proxy.resumed_update import FIELDS
from rl_fault_proxy.resumed_update_pair import audit


def receipt(algorithm="grpo"):
    roles = FIELDS[algorithm]
    inputs = {
        f"sample-{index}": {"group": f"group-{index // 4}", "policy": 50,
                            "trajectory": f"response-{index}", "mask": f"mask-{index}",
                            "reward": f"reward-{index}"}
        for index in range(32)
    }
    dispatch = {}
    workers = {}
    for role, aliases in roles.items():
        dispatch[role] = {
            sample_id: {"trajectory": row["trajectory"], "mask": row["mask"], "reward": row["reward"],
                        "active_tokens": 3, "fields": {alias: f"{sample_id}-{alias}" for alias in aliases}}
            for sample_id, row in inputs.items()
        }
        workers[role] = {}
        for rank in ("0", "1"):
            rows = []
            start = 16 * int(rank)
            for sample_id, row in list(dispatch[role].items())[start:start + 16]:
                rows.append({"id": sample_id, "trajectory": row["trajectory"], "mask": row["mask"], "loss_mask": row["mask"],
                             "active_tokens": row["active_tokens"], "fields": dict(row["fields"])})
            workers[role][rank] = {
                "local_tokens": 48, "denominators": [96, 96], "rows": rows,
                "optimizer": {"steps_before": [50, 50], "steps_after": [51, 51],
                              "scheduler_epoch": 50, "learning_rates": [3e-6],
                              "parameters_before": ["weight", "bias"], "parameters_after": ["updated", "bias"]},
            }
    continuous = {
        "step": 51, "checkpoint_id": "checkpoint-50", "input": inputs, "dispatch": dispatch, "worker": workers,
        "commit": {sample_id: {"mask": row["mask"], "response_length": 6, "active_ranges": [[0, 1], [3, 5]]}
                   for sample_id, row in inputs.items()},
    }
    resumed = deepcopy(continuous)
    resumed["restore"] = {
        "dataloader": True,
        "ranks": {role: {rank: {"model": True, "optimizer": True, "rng": True, "scheduler_step": 50}
                         for rank in ("0", "1")} for role in roles},
    }
    return {"schema": "resume-update-pair/v1", "run_id": "paired-test", "algorithm": algorithm,
            "checkpoint_step": 50, "checkpoint_id": "checkpoint-50",
            "continuous": continuous, "resumed": resumed}


class ResumedUpdatePairTests(unittest.TestCase):
    def test_healthy_grpo_and_ppo_pairs(self):
        for algorithm, roles in FIELDS.items():
            with self.subTest(algorithm=algorithm):
                stage, kind, _, summary = audit(receipt(algorithm))
                self.assertEqual((stage, kind), (None, None))
                self.assertEqual(summary["algorithm"], algorithm)
                self.assertEqual(summary["checkpoint_step"], 50)
                self.assertEqual(summary["step"], 51)
                self.assertEqual(summary["trajectories"], 32)
                self.assertEqual(summary["active_tokens"], {role: 96 for role in roles})
                self.assertEqual(summary["rank_active_tokens"], {role: {"0": 48, "1": 48} for role in roles})

    def test_duplicate_on_one_rank_fails_with_same_row_count_and_denominator(self):
        value = receipt()
        rank = value["resumed"]["worker"]["actor"]["1"]
        rank["rows"][1] = deepcopy(rank["rows"][0])
        stage, kind, detail, _ = audit(value)
        self.assertEqual((stage, kind), ("worker_loss", "failed_check"))
        self.assertIn("resumed actor rank 1", detail)

    def test_missing_worker_rank_is_incomplete(self):
        value = receipt()
        del value["resumed"]["worker"]["actor"]["1"]
        stage, kind, detail, _ = audit(value)
        self.assertEqual((stage, kind), ("worker_loss", "missing_evidence"))
        self.assertIn("resumed actor rank 1", detail)

    def test_equal_payloads_still_have_distinct_sample_ids(self):
        value = receipt()
        for arm in (value["continuous"], value["resumed"]):
            source, target = "sample-16", "sample-17"
            arm["input"][target] = deepcopy(arm["input"][source])
            arm["dispatch"]["actor"][target] = deepcopy(arm["dispatch"]["actor"][source])
            arm["commit"][target] = deepcopy(arm["commit"][source])
            rows = arm["worker"]["actor"]["1"]["rows"]
            rows[1] = dict(deepcopy(rows[0]), id=target)
        self.assertEqual(audit(value)[:2], (None, None))
        bad = value["resumed"]["worker"]["actor"]["1"]["rows"]
        bad[1]["id"] = bad[0]["id"]
        self.assertEqual(audit(value)[:2], ("worker_loss", "failed_check"))

    def test_equal_but_unbalanced_arms_do_not_pass(self):
        value = receipt()
        for arm in (value["continuous"], value["resumed"]):
            workers = arm["worker"]["actor"]
            workers["0"]["rows"].append(workers["1"]["rows"].pop())
        self.assertEqual(audit(value)[:2], ("worker_loss", "failed_check"))

    def test_denominator_is_the_sum_of_tokens_across_ranks(self):
        value = receipt()
        rank = value["resumed"]["worker"]["actor"]["1"]
        rank["denominators"][1] = rank["local_tokens"]
        stage, kind, detail, _ = audit(value)
        self.assertEqual((stage, kind), ("worker_loss", "failed_check"))
        self.assertIn("resumed actor rank 1", detail)
        self.assertIn("denominator", detail)

    def test_ppo_requires_both_roles_at_restore_dispatch_and_worker(self):
        for role in ("critic", "actor"):
            for stage, location in (("restore", "restore"), ("dispatch", "dispatch"), ("worker_loss", "worker")):
                with self.subTest(role=role, stage=stage):
                    value = receipt("ppo")
                    role_records = value["resumed"][location]
                    if stage == "restore":
                        role_records = role_records["ranks"]
                    del role_records[role]
                    actual_stage, kind, detail, _ = audit(value)
                    self.assertEqual((actual_stage, kind), (stage, "missing_evidence"))
                    self.assertIn(role, detail)

    def test_exchanging_rank_rows_fails_with_unchanged_global_cohort(self):
        value = receipt()
        ranks = value["resumed"]["worker"]["actor"]
        first, second = ranks["0"]["rows"], ranks["1"]["rows"]
        first[0], second[0] = second[0], first[0]
        stage, kind, detail, _ = audit(value)
        self.assertEqual((stage, kind), ("worker_loss", "failed_check"))
        self.assertIn("actor rank 0", detail)

    def test_loss_fields_match_their_own_arm_dispatch(self):
        value = receipt()
        value["resumed"]["dispatch"]["actor"]["sample-0"]["fields"]["advantages"] = "resumed-advantage"
        row = value["resumed"]["worker"]["actor"]["0"]["rows"][0]
        self.assertEqual(audit(value)[:2], ("worker_loss", "failed_check"))
        row["fields"]["advantages"] = "resumed-advantage"
        self.assertEqual(audit(value)[:2], (None, None))

    def test_commit_token_totals_are_independent_of_worker_local_tokens(self):
        value = receipt()
        value["resumed"]["commit"]["sample-0"]["active_ranges"] = [[0, 1], [3, 4]]
        self.assertEqual(audit(value)[:2], ("commit", "failed_check"))

    def test_sampled_pre_update_parameters_match_across_arms(self):
        value = receipt()
        optimizer = value["resumed"]["worker"]["actor"]["0"]["optimizer"]
        optimizer["parameters_before"][0] = "different-weight"
        self.assertEqual(audit(value)[:2], ("optimizer", "failed_check"))

    def test_invoked_learning_rate_matches_continuous_update(self):
        value = receipt()
        value["resumed"]["worker"]["actor"]["1"]["optimizer"]["learning_rates"] = [6e-6]
        self.assertEqual(audit(value)[:2], ("optimizer", "failed_check"))

    def test_public_diagnostic_reports_rank_counts(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "pair.json"
            path.write_text(json.dumps(receipt()), encoding="utf-8")
            report = resumed_update_evidence(path)
        self.assertEqual(report["check_status"], "worker_observed")
        self.assertEqual(report["last_verified_stage"], "commit")
        self.assertIn("96 total (rank 0 48, rank 1 48)", render_text(report))

    def test_invalid_value_is_rejected_even_with_missing_earlier_evidence(self):
        value = receipt()
        del value["resumed"]["restore"]
        value["resumed"]["worker"]["actor"]["1"]["denominators"] = [True]
        with self.assertRaises(ContractError):
            audit(value)
