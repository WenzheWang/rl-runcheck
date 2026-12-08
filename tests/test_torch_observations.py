"""Focused checks for the optional PyTorch observation boundary."""

import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.torch_observations import summarize_tensors

try:
    import torch
except (ImportError, OSError):
    torch = None


@unittest.skipIf(torch is None, "PyTorch is unavailable")
class TorchObservations(unittest.TestCase):
    def test_finite_nonfinite_and_missing(self):
        actual = summarize_tensors({
            "finite": torch.tensor([1.0, -2.0]),
            "bad": torch.tensor([float("nan"), float("inf"), -float("inf")]),
            "absent": None,
        })
        self.assertEqual(actual, {
            "tensor_count": 2, "element_count": 5,
            "missing_tensor_count": 1, "nonfinite_count": 3,
        })
        self.assertTrue(all(type(value) is int for value in actual.values()))

    def test_all_missing_and_empty_tensor(self):
        self.assertEqual(summarize_tensors({"absent": None}), {
            "tensor_count": 0, "element_count": 0,
            "missing_tensor_count": 1, "nonfinite_count": 0,
        })
        self.assertEqual(summarize_tensors({"empty": torch.empty(0)}), {
            "tensor_count": 1, "element_count": 0,
            "missing_tensor_count": 0, "nonfinite_count": 0,
        })

    def test_invalid_mapping_and_tensor_types(self):
        for value in ({}, [], {"": torch.tensor([1.0])},
                      {3: torch.tensor([1.0])}, {"bad": [1.0]},
                      {"int": torch.tensor([1])},
                      {"complex": torch.tensor([1j])},
                      {"meta": torch.empty(1, device="meta")},
                      {"sparse": torch.eye(2).to_sparse()}):
            with self.subTest(value=str(value)), self.assertRaises(ContractError):
                summarize_tensors(value)

    def test_no_mutation_or_grad_graph(self):
        tensor = torch.tensor([1.0, float("nan")], requires_grad=True)
        original = tensor.detach().clone()
        result = summarize_tensors({"gradient": tensor})
        self.assertEqual(result["nonfinite_count"], 1)
        torch.testing.assert_close(tensor.detach(), original, equal_nan=True)
        self.assertTrue(tensor.requires_grad)
        self.assertIsNone(tensor.grad)
        self.assertTrue(all(type(value) is int for value in result.values()))

    def test_cuda_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        result = summarize_tensors({"cuda": torch.tensor([1.0, float("inf")], device="cuda")})
        self.assertEqual(result["nonfinite_count"], 1)
        self.assertEqual(result["element_count"], 2)


if __name__ == "__main__":
    unittest.main()
