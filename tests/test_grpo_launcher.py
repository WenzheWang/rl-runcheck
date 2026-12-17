"""Replay one native recovery and scoped evidence contradictions."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from rl_fault_proxy.grpo_launcher import audit


CASE = Path(__file__).resolve().parents[1] / "examples/ascend-grpo-launcher/receipt.json"


def row(receipt, event, update=None):
    return next(item for item in receipt["resume"]
                if item["event"] == event and (update is None or item.get("update") == update))


class GRPOLauncherTests(unittest.TestCase):
    def setUp(self):
        self.receipt = json.loads(CASE.read_bytes())

    def test_native_recovery(self):
        stage, kind, _, result = audit(self.receipt)
        self.assertIsNone(stage)
        self.assertIsNone(kind)
        self.assertEqual(result["target_scheduler_tokens"], 3)
        self.assertEqual(result["target_delivered_tokens"], 3)
        self.assertEqual(result["neighbor_delivered_tokens"], 96)
        self.assertEqual(result["actual_loss_rows"], 4)
        self.assertEqual(result["actual_mask_tokens"], 128)
        self.assertEqual(result["loss_request_readbacks"], {"observed": 1, "total": 4})
        self.assertTrue(result["sample_changed_on_update"])

    def test_optional_missing_evidence_keeps_first_boundary(self):
        self.receipt["resume"].remove(row(self.receipt, "publisher_expected", 2))
        stage, kind, _, result = audit(self.receipt)
        self.assertEqual((stage, kind), ("updated_publication", "missing_evidence"))
        self.assertEqual(result["stages"]["worker_loss"]["status"], "verified")

    def test_readback_from_wrong_update_is_a_contradiction(self):
        receipt = self.receipt
        row(receipt, "receiver_apply_returned", 2)["publication_id"] = row(
            receipt, "publisher_expected", 1
        )["publication_id"]
        self.assertEqual(audit(receipt)[:2], ("updated_publication", "failed_check"))

    def test_out_of_order_checkpoint_evidence_rejected(self):
        self.receipt["checkpoint"]["rechecked"].reverse()
        self.assertEqual(audit(self.receipt)[:2], ("checkpoint", "failed_check"))

    def test_seed_completion_must_precede_restore(self):
        self.receipt["seed"][0]["time_ns"] = row(self.receipt, "trainer_load_returned")["time_ns"] + 1
        self.assertEqual(audit(self.receipt)[:2], ("checkpoint", "failed_check"))

    def test_pair_rejects_extra_even_if_duplicated_request(self):
        target = row(self.receipt, "controlled_pair_complete")["arms"]["targeted"]
        target["request_sha256"].append(target["request_sha256"][0])
        self.assertEqual(audit(self.receipt)[:2], ("targeted_abort", "failed_check"))

    def test_first_reply_from_other_process_or_policy_is_a_failed_check(self):
        reply = row(self.receipt, "native_generate_returned")
        for key, value in (("pid", 99), ("admitted_step", 2)):
            with self.subTest(key=key):
                original = reply[key]
                reply[key] = value
                self.assertEqual(audit(self.receipt)[:2], ("first_request", "failed_check"))
                reply[key] = original

    def test_loss_and_dispatch_cannot_agree_on_unobserved_request(self):
        loss = row(self.receipt, "worker_policy_loss")
        dispatch = row(self.receipt, "trainer_actor_dispatch", 2)
        index = dispatch["request_sha256"].index(loss["request_sha256"][1])
        loss["request_sha256"][1] = dispatch["request_sha256"][index] = "0" * 64
        self.assertEqual(audit(self.receipt)[:2], ("worker_loss", "failed_check"))

    def test_second_consumed_request_cannot_use_a_stale_weight(self):
        admissions = [item for item in self.receipt["resume"] if item["event"] == "native_generate_admitted"
                      and item["policy_step"] == 1]
        snapshots = deepcopy(admissions[0]["worker_snapshots"])
        snapshots[0]["active"]["sha256"] = "0" * 64
        admissions[1]["worker_snapshots"] = snapshots
        self.assertEqual(audit(self.receipt)[:2], ("worker_loss", "failed_check"))

    def test_additional_matching_readback_updates_coverage(self):
        admissions = [item for item in self.receipt["resume"] if item["event"] == "native_generate_admitted"
                      and item["policy_step"] == 1]
        admissions[1]["worker_snapshots"] = deepcopy(admissions[0]["worker_snapshots"])
        stage, kind, _, result = audit(self.receipt)
        self.assertEqual((stage, kind), (None, None))
        self.assertEqual(result["loss_request_readbacks"], {"observed": 2, "total": 4})

    def test_publication_after_first_reply_can_overlap_a_consumed_request(self):
        first_reply = row(self.receipt, "native_generate_returned")
        for event, offset in (("rollout_publish_start", 1), ("rollout_publish_returned", 2)):
            new_event = row(self.receipt, event, 3).copy()
            new_event.update(update=4, publication_id="0" * 32, time_ns=first_reply["time_ns"] + offset)
            self.receipt["resume"].append(new_event)
        self.assertEqual(audit(self.receipt)[:2], ("worker_loss", "failed_check"))

    def test_loss_and_dispatch_cannot_agree_on_wrong_token_total(self):
        row(self.receipt, "worker_policy_loss")["active_tokens"] += 1
        row(self.receipt, "trainer_actor_dispatch", 2)["active_tokens"] += 1
        self.assertEqual(audit(self.receipt)[:2], ("worker_loss", "failed_check"))

    def test_missing_second_loss_call_reports_missing_evidence(self):
        losses = [item for item in self.receipt["resume"] if item["event"] == "worker_policy_loss"]
        self.receipt["resume"].remove(losses[1])
        self.assertEqual(audit(self.receipt)[:2], ("worker_loss", "missing_evidence"))

    def test_missing_recovery_probe_reports_missing_evidence(self):
        del row(self.receipt, "controlled_pair_complete")["first_after_resume"]
        self.assertEqual(audit(self.receipt)[:2], ("targeted_abort", "missing_evidence"))

    def test_publisher_update_mismatch_is_not_missing(self):
        row(self.receipt, "rollout_publish_returned", 2)["update"] = 9
        self.assertEqual(audit(self.receipt)[:2], ("updated_publication", "failed_check"))

    def test_after_update_admission_without_completed_publication_fails(self):
        row(self.receipt, "rollout_publish_returned", 2)["time_ns"] += 500_000_000
        self.assertEqual(audit(self.receipt)[:2], ("next_request", "failed_check"))

    def test_missing_post_update_requests_does_not_invalidate_publication(self):
        self.receipt["resume"] = [item for item in self.receipt["resume"]
                                  if item["event"] != "native_generate_admitted" or item["policy_step"] != 2]
        stage, kind, _, result = audit(self.receipt)
        self.assertEqual((stage, kind), ("next_request", "missing_evidence"))
        self.assertEqual(result["stages"]["updated_publication"]["status"], "verified")

    def test_shape_change_does_not_prove_weight_change(self):
        for event in ("publisher_expected", "receiver_apply_returned"):
            row(self.receipt, event, 2)["sample"]["shape"][0] += 1
        self.assertEqual(audit(self.receipt)[:2], ("updated_publication", "failed_check"))

    def test_caller_delivery_must_match_scheduler_boundary(self):
        target = row(self.receipt, "controlled_pair_complete")["arms"]["targeted"]
        target["delivered_tokens"][0] = target["target_scheduler_terminal"]["output_tokens"] + 1
        self.assertEqual(audit(self.receipt)[:2], ("targeted_abort", "failed_check"))

    def test_worker_loss_cannot_consume_trajectory_from_another_request(self):
        row(self.receipt, "worker_policy_loss")["request_sha256"][0] = "unrelated"
        self.assertEqual(audit(self.receipt)[:2], ("worker_loss", "failed_check"))

    def test_first_post_update_reply_requires_matching_live_readback(self):
        admission = next(item for item in self.receipt["resume"] if item["event"] == "native_generate_admitted"
                         and item["policy_step"] == 2)
        admission["worker_snapshots"][0]["active"]["sha256"] = "0" * 64
        self.assertEqual(audit(self.receipt)[:2], ("next_request", "failed_check"))
