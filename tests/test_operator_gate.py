import copy
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl_fault_proxy.cli import main
from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.operator_gate import evaluate_operator


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/operator-gate.json"


class OperatorGateTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(EXAMPLE.read_text())

    def test_actor_forward_backward_and_no_promotion(self):
        result = evaluate_operator(self.spec)
        self.assertEqual(result["status"], "numerical_pass")
        self.assertFalse(result["target_dispatch_observed"])
        self.assertFalse(result["target_trace_bytes_verified"])
        self.assertFalse(result["input_tensor_bytes_verified"])
        self.assertEqual(result["promotion"], "requires_full_rl_quality_performance_and_target_trace")
        self.assertEqual(len(result["cases"]), 2)
        self.assertIn("gradient:x", result["cases"][0]["comparisons"])

    def test_rtol_and_absolute_failure(self):
        self.spec["cases"][1]["candidate"]["forward"]["values"][1] += 1e-6
        self.assertEqual(evaluate_operator(self.spec)["status"], "numerical_pass")
        self.spec["cases"][1]["candidate"]["forward"]["values"][1] = 1.1
        result = evaluate_operator(self.spec)
        self.assertEqual(result["status"], "numerical_fail")
        self.assertEqual(result["cases"][1]["comparisons"]["forward"]["failures"], 1)

    def test_cli_ci_rejects_gradient_regression_with_matching_forward(self):
        with TemporaryDirectory() as directory:
            fixture = Path(directory) / "operator.json"
            fixture.write_text(json.dumps(self.spec), encoding="utf-8")
            arguments = ["check-operator", str(fixture)]
            strict_arguments = [*arguments, "--exit-policy", "ci"]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(strict_arguments), 0)

            self.spec["cases"][0]["candidate"]["gradients"]["x"]["values"][0] += 1
            fixture.write_text(json.dumps(self.spec), encoding="utf-8")
            for invocation, code in ((arguments, 0), (strict_arguments, 10)):
                with self.subTest(code=code), redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main(invocation), code)
                    case = json.loads(output.getvalue())["cases"][0]["comparisons"]
                    self.assertEqual(case["forward"]["failures"], 0)
                    self.assertEqual(case["gradient:x"]["failures"], 1)

            self.spec["cases"][0]["candidate"]["gradients"] = {}
            fixture.write_text(json.dumps(self.spec), encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(strict_arguments), 2)

    def test_identity_shape_and_gradient_coverage_rejected(self):
        changes = []
        wrong = copy.deepcopy(self.spec)
        wrong["cases"][0]["candidate"]["input_sha256"] = "other"
        changes.append(wrong)
        wrong = copy.deepcopy(self.spec)
        wrong["cases"][0]["candidate"]["forward"]["shape"] = [1, 2]
        changes.append(wrong)
        wrong = copy.deepcopy(self.spec)
        wrong["cases"][0]["candidate"]["gradients"] = {}
        changes.append(wrong)
        wrong = copy.deepcopy(self.spec)
        for side in ("oracle", "candidate"):
            wrong["cases"][0][side]["gradients"]["x"]["shape"] = [1, 2]
        changes.append(wrong)
        wrong = copy.deepcopy(self.spec)
        wrong["cases"][0]["inputs"]["x"]["dtype"] = "float16"
        changes.append(wrong)
        for value in changes:
            with self.assertRaises(ContractError):
                evaluate_operator(value)

    def test_nonfinite_boolean_and_missing_cases_rejected(self):
        wrong = copy.deepcopy(self.spec)
        wrong["cases"][0]["oracle"]["forward"]["values"][0] = float("nan")
        with self.assertRaises(ContractError):
            evaluate_operator(wrong)
        wrong = copy.deepcopy(self.spec)
        wrong["cases"][0]["oracle"]["forward"]["values"][0] = True
        with self.assertRaises(ContractError):
            evaluate_operator(wrong)
        wrong = copy.deepcopy(self.spec)
        wrong["cases"] = wrong["cases"][:1]
        with self.assertRaises(ContractError):
            evaluate_operator(wrong)

    def test_rollout_forward_only_and_target_dispatch(self):
        case = copy.deepcopy(self.spec["cases"][0])
        case["inputs"]["x"]["requires_grad"] = False
        from rl_fault_proxy.contracts import canonical_hash
        case["input_sha256"] = canonical_hash(case["inputs"])
        for side in ("oracle", "candidate"):
            case[side]["input_sha256"] = case["input_sha256"]
            case[side]["gradients"] = {}
        case["stage"] = "forward"
        spec = {"schema_version": 1, "operator": "synthetic_masked_norm", "role": "rollout",
                "source": "target_observed", "dispatch": {"backend": "ascend_npu", "trace_sha256": "a" * 64, "observed_operator": "synthetic_masked_norm"},
                "cases": [case]}
        result = evaluate_operator(spec)
        self.assertEqual(result["status"], "numerical_pass")
        self.assertTrue(result["target_dispatch_declared"])
        self.assertFalse(result["target_dispatch_observed"])
        self.assertFalse(result["target_trace_bytes_verified"])
        spec["dispatch"]["observed_operator"] = "other"
        with self.assertRaises(ContractError):
            evaluate_operator(spec)
        spec["dispatch"]["observed_operator"] = "synthetic_masked_norm"
        spec["dispatch"]["trace_sha256"] = "trace-id"
        with self.assertRaises(ContractError):
            evaluate_operator(spec)


if __name__ == "__main__":
    unittest.main()
