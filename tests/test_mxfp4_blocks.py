"""Small public MXFP4 vectors and logical-storage counterexamples."""

import copy
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.mxfp4_blocks import (compare, decode_block, decode_e2m1,
                                         decode_e8m0, load_snapshot, main,
                                         unpack_codes)


def snapshot(data_hex="0123456789abcdef" * 2, scale_hex="7f"):
    return {"schema_version": 1,
            "identity": {"logical_shard_id": "expert-0/rank-0", "weight_id": "mlp.w1"},
            "expected_policy_version": "p7", "policy_version": "p7",
            "format": "ocp_mxfp4_e2m1_e8m0",
            "layout": "logical_linear_low_nibble_even",
            "blocks": [{"data_hex": data_hex, "scale_hex": scale_hex}]}


class Mxfp4BlocksTests(unittest.TestCase):
    def test_public_e2m1_table_and_negative_zero(self):
        self.assertEqual(tuple(decode_e2m1(code) for code in range(8)),
                         (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
        self.assertEqual(tuple(decode_e2m1(code) for code in range(9, 16)),
                         (-0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0))
        self.assertEqual(math.copysign(1.0, decode_e2m1(8)), -1.0)
        with self.assertRaises(ContractError):
            decode_e2m1(16)
        with self.assertRaises(ContractError):
            decode_e2m1(True)

    def test_scale_zero_is_finite_minimum_and_ff_rejected(self):
        self.assertEqual(decode_e8m0(0), 2.0 ** -127)
        self.assertEqual(decode_e8m0(127), 1.0)
        self.assertEqual(decode_e8m0(254), 2.0 ** 127)
        with self.assertRaises(ContractError):
            decode_e8m0(255)
        with self.assertRaisesRegex(ContractError, "0xff"):
            compare(snapshot(scale_hex="ff"), snapshot())

    def test_low_nibble_is_even_logical_index(self):
        data = bytes.fromhex("21" + "00" * 15)
        self.assertEqual(unpack_codes(data)[:4], (1, 2, 0, 0))
        self.assertEqual(decode_block(data, 127)[:2], (0.5, 1.0))
        self.assertEqual(decode_block(bytes.fromhex("08" + "00" * 15), 127)[:2],
                         (0.0, -0.0))

    def test_exact_match(self):
        result = compare(snapshot(), snapshot())
        self.assertEqual(result["status"], "match")
        self.assertEqual(result["code_difference_count"], 0)
        self.assertEqual(result["scale_difference_count"], 0)

    def test_code_difference_reports_first_logical_position(self):
        expected = snapshot(data_hex="00" * 16)
        observed = snapshot(data_hex="10" + "00" * 15)
        result = compare(expected, observed)
        self.assertEqual(result["status"], "different")
        self.assertEqual(result["code_difference_count"], 1)
        self.assertEqual(result["decoded_difference_count"], 1)
        self.assertEqual(result["first_code_difference"],
                         {"block_index": 0, "element_index": 1,
                          "global_element_index": 1,
                          "expected_code_hex": "0", "observed_code_hex": "1"})

    def test_scale_only_zero_block_is_not_falsely_equivalent(self):
        expected = snapshot(data_hex="00" * 16, scale_hex="00")
        observed = snapshot(data_hex="00" * 16, scale_hex="7f")
        result = compare(expected, observed)
        self.assertEqual(result["status"], "different")
        self.assertEqual(result["code_difference_count"], 0)
        self.assertEqual(result["scale_difference_count"], 1)
        self.assertEqual(result["decoded_difference_count"], 0)
        self.assertEqual(result["first_scale_difference"]["block_index"], 0)

    def test_scale_only_nonzero_reports_decoded_position(self):
        expected = snapshot(data_hex="01" + "00" * 15, scale_hex="7f")
        observed = snapshot(data_hex="01" + "00" * 15, scale_hex="80")
        result = compare(expected, observed)
        self.assertEqual(result["code_difference_count"], 0)
        self.assertEqual(result["scale_difference_count"], 1)
        self.assertEqual(result["decoded_difference_count"], 1)
        self.assertEqual(result["first_decoded_difference"],
                         {"block_index": 0, "element_index": 0,
                          "global_element_index": 0,
                          "expected_value": 0.5, "observed_value": 1.0})

    def test_negative_zero_code_differs_despite_equal_numeric_value(self):
        result = compare(snapshot(data_hex="00" * 16),
                         snapshot(data_hex="08" + "00" * 15))
        self.assertEqual(result["status"], "different")
        self.assertEqual(result["code_difference_count"], 1)
        self.assertEqual(result["decoded_difference_count"], 0)

    def test_stale_version_reported_without_storage_difference(self):
        observed = snapshot()
        observed["policy_version"] = "p6"
        result = compare(snapshot(), observed)
        self.assertEqual(result["stale_policy_sides"], ["observed"])
        self.assertEqual(result["status"], "different")
        self.assertEqual(result["code_difference_count"], 0)

    def test_identity_expected_version_layout_and_shape_must_match(self):
        for change in (
            lambda x: x["identity"].update(weight_id="mlp.w2"),
            lambda x: x.update(expected_policy_version="p8"),
            lambda x: x.update(layout="physical_transposed"),
            lambda x: x.update(format="nvfp4"),
            lambda x: x["blocks"].append(copy.deepcopy(x["blocks"][0])),
        ):
            with self.subTest(change=change):
                observed = snapshot()
                change(observed)
                with self.assertRaises(ContractError):
                    compare(snapshot(), observed)

    def test_malformed_bytes_and_extra_fields_fail_closed(self):
        for change in (
            lambda x: x["blocks"][0].update(data_hex="00" * 15),
            lambda x: x["blocks"][0].update(data_hex="0g" * 16),
            lambda x: x["blocks"][0].update(scale_hex=" 0"),
            lambda x: x.update(untrusted=True),
            lambda x: x.update(schema_version=True),
            lambda x: x.update(blocks=[]),
        ):
            with self.subTest(change=change):
                bad = snapshot()
                change(bad)
                with self.assertRaises(ContractError):
                    compare(bad, snapshot())

    def test_cli_exit_codes_and_duplicate_json_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            expected = Path(directory) / "expected.json"
            observed = Path(directory) / "observed.json"
            expected.write_text(json.dumps(snapshot()), encoding="utf-8")
            observed.write_text(json.dumps(snapshot()), encoding="utf-8")
            with redirect_stdout(StringIO()) as stdout:
                self.assertEqual(main([str(expected), str(observed)]), 0)
            self.assertEqual(json.loads(stdout.getvalue())["status"], "match")
            stale = snapshot()
            stale["policy_version"] = "p6"
            observed.write_text(json.dumps(stale), encoding="utf-8")
            with redirect_stdout(StringIO()):
                self.assertEqual(main([str(expected), str(observed)]), 1)
            observed.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(main([str(expected), str(observed)]), 2)
            with self.assertRaises(ContractError):
                load_snapshot(observed)


if __name__ == "__main__":
    unittest.main()
