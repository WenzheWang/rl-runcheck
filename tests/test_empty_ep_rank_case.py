import copy
import importlib.util
from pathlib import Path
import unittest


CASE = Path(__file__).resolve().parents[1] / "examples" / "empty-ep-rank" / "check.py"
SPEC = importlib.util.spec_from_file_location("empty_ep_rank_case", CASE)
case = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(case)


class EmptyEpRankCaseTests(unittest.TestCase):
    def test_control_and_single_fault_keep_the_same_route_and_outputs(self):
        healthy = case.make_receipt()
        fault = case.make_receipt(skip_empty_rank_dispatch=True)
        good, bad = case.check(healthy), case.check(fault)
        self.assertEqual(good["status"], "healthy")
        self.assertIsNone(good["first_boundary"])
        self.assertEqual(bad["status"], "fault_observed")
        self.assertEqual(bad["first_boundary"], "dispatch.rank_1_participation")
        self.assertEqual(bad["missing_rows"], [{"stage": "dispatch", "rank": 1}])
        self.assertEqual(good["empty_rank_dispatch_counts"], [0, 0, 0])
        self.assertIn(2, good["empty_experts"])
        self.assertEqual(good["token_outputs"], bad["token_outputs"])
        route = [row for row in healthy["rows"] if row["stage"] == "route"]
        self.assertEqual([[item["expert"] for item in row["selected"]] for row in route],
                         [[0, 1], [1, 0]])
        dispatch = [row for row in healthy["rows"] if row["stage"] == "dispatch"]
        self.assertEqual([len(row["sent"]) for row in dispatch], [2, 2])
        self.assertEqual([len(row["received"]) for row in dispatch], [4, 0])

    def test_malformed_duplicate_foreign_and_changed_rows_are_rejected(self):
        for mutation in ("malformed", "duplicate", "foreign", "changed", "other_missing",
                         "reordered"):
            with self.subTest(mutation=mutation):
                receipt = copy.deepcopy(case.make_receipt())
                if mutation == "malformed":
                    receipt["rows"].append({"stage": "dispatch", "rank": "1"})
                elif mutation == "duplicate":
                    receipt["rows"].append(copy.deepcopy(receipt["rows"][0]))
                elif mutation == "foreign":
                    receipt["rows"].append({"stage": "dispatch", "rank": 2})
                elif mutation == "changed":
                    receipt["rows"][3]["local_counts"] = [1, 0, 0]
                elif mutation == "reordered":
                    receipt["rows"][0], receipt["rows"][1] = (
                        receipt["rows"][1], receipt["rows"][0])
                else:
                    receipt["rows"] = [row for row in receipt["rows"]
                                       if (row["stage"], row["rank"]) != ("expert", 1)]
                with self.assertRaises(ValueError):
                    case.check(receipt)

    def test_configuration_and_route_cannot_be_silently_changed(self):
        for field, replacement in (("top_k", 6), ("expert_owners", [0] * 6),
                                   ("tokens", [])):
            with self.subTest(field=field):
                receipt = case.make_receipt()
                receipt[field] = replacement
                with self.assertRaises(ValueError):
                    case.check(receipt)


if __name__ == "__main__":
    unittest.main()
