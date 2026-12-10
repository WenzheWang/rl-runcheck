"""Fixed-shape replay uses the original call and physical row on each side."""
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.fixed_linear_replay import replay_linear_positions

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is unavailable")
class FixedLinearReplayTests(unittest.TestCase):
    def setUp(self):
        left = torch.arange(24, dtype=torch.float64).reshape(6, 4)
        right = torch.arange(32, dtype=torch.float64).reshape(8, 4)
        right[[5, 1, 7]] = left[[2, 0, 4]]
        self.calls = []
        weight = torch.arange(28, dtype=torch.float64).reshape(7, 4)
        self.args = dict(pair="prefill_actor", stage="layer.head", changed_variable="rows",
                         rows=[(2, 2, 5), (11, 0, 1), (18, 4, 7)], column_start=2,
                         left_input=left, right_input=right,
                         observed_left=(left @ weight.T)[[2, 0, 4], 2:5],
                         observed_right=(right @ weight[:6].T)[[5, 1, 7], 2:5])

        def projector(operand, parameter):
            def project(actual):
                self.assertIs(actual, operand)
                self.calls.append(tuple(actual.shape))
                return actual @ parameter.T
            return project

        self.args.update(project_left=projector(left, weight), project_right=projector(right, weight[:6]))

    def test_one_call_per_side_matches_separate_full_shape_calls(self):
        self.args["observed_right"][1, 0] += 0.125
        grouped = replay_linear_positions(**self.args)
        self.assertEqual(self.calls, [(6, 4), (8, 4)])
        self.calls.clear()
        separate = []
        for i, row in enumerate(self.args["rows"]):
            separate += replay_linear_positions(**dict(self.args, rows=[row],
                observed_left=self.args["observed_left"][i:i+1], observed_right=self.args["observed_right"][i:i+1]))
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(grouped, separate)
        self.assertEqual(grouped[1]["observed_output_max_abs"], 0.125)
        self.assertEqual(grouped[1]["replay_residuals"], {"prefill": 0.0, "actor": 0.125})
        self.assertEqual([r["position"] for r in grouped], [2, 11, 18])

    def test_bad_rows_are_rejected_before_projection(self):
        for rows in ([(2, 2, 5), (5, 2, 1), (8, 4, 7)], [(2, 2, 8), (11, 0, 1), (18, 4, 7)],
                     [(2, 2, 5), (2, 0, 1), (18, 4, 7)], [(2, 2, 5), (11, 0, 5), (18, 4, 7)]):
            with self.subTest(rows=rows), self.assertRaises(ContractError):
                replay_linear_positions(**dict(self.args, rows=rows))
        self.assertEqual(self.calls, [])

    def test_nonfinite_or_wrong_shape_cannot_return_controls(self):
        for output in (torch.zeros(3, 5), torch.zeros(6, 4), torch.full((6, 6), float("nan"))):
            with self.subTest(shape=list(output.shape)), self.assertRaises(ContractError):
                replay_linear_positions(**dict(self.args, project_left=lambda x: output))

    def test_projection_cannot_erase_the_original_input_gap(self):
        left = torch.tensor([[1.0]])
        right = torch.tensor([[2.0]])
        calls = []

        def mutating_projection(operand):
            calls.append(operand)
            output = operand.clone()
            operand.zero_()
            return output

        with self.assertRaisesRegex(ContractError, "modified an input"):
            replay_linear_positions(
                pair="prefill_actor", stage="layer.head", changed_variable="rows",
                rows=[(0, 0, 0)], left_input=left, right_input=right,
                project_left=mutating_projection, project_right=mutating_projection,
                observed_left=torch.tensor([[1.0]]), observed_right=torch.tensor([[2.0]]),
            )
        self.assertEqual(calls, [left])

    def test_first_projection_cannot_change_the_other_input(self):
        calls = []

        def project_left(operand):
            calls.append("left")
            self.args["right_input"].zero_()
            return operand @ torch.arange(28, dtype=torch.float64).reshape(7, 4).T

        def project_right(operand):
            calls.append("right")
            return operand

        with self.assertRaisesRegex(ContractError, "modified an input"):
            replay_linear_positions(**dict(self.args, project_left=project_left, project_right=project_right))
        self.assertEqual(calls, ["left"])

    def test_inference_mode_rejects_mutation_without_version_counters(self):
        with torch.inference_mode():
            left = torch.tensor([[1.0]])
            right = torch.tensor([[2.0]])

            def mutating_projection(operand):
                output = operand.clone()
                operand.zero_()
                return output

            with self.assertRaisesRegex(ContractError, "modified an input"):
                replay_linear_positions(
                    pair="prefill_actor", stage="layer.head", changed_variable="rows",
                    rows=[(0, 0, 0)], left_input=left, right_input=right,
                    project_left=mutating_projection, project_right=mutating_projection,
                    observed_left=torch.tensor([[1.0]]), observed_right=torch.tensor([[2.0]]),
                )

            records = replay_linear_positions(
                pair="prefill_actor", stage="layer.head", changed_variable="rows",
                rows=[(0, 0, 0)], left_input=torch.tensor([[1.0]]), right_input=torch.tensor([[2.0]]),
                project_left=lambda operand: operand, project_right=lambda operand: operand,
                observed_left=torch.tensor([[1.0]]), observed_right=torch.tensor([[2.0]]),
            )
        self.assertEqual(records[0]["shared_input_max_abs"], 1.0)
