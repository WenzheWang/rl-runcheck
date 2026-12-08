"""Compare already normalized, logical OCP MXFP4 weight blocks.

Usage: python -m rl_fault_proxy.mxfp4_blocks expected.json observed.json

Each JSON file has exactly these fields::

    {"schema_version": 1,
     "identity": {"logical_shard_id": "...", "weight_id": "..."},
     "expected_policy_version": "...", "policy_version": "...",
     "format": "ocp_mxfp4_e2m1_e8m0",
     "layout": "logical_linear_low_nibble_even",
     "blocks": [{"data_hex": "<16 packed bytes>", "scale_hex": "<1 byte>"}]}

Block order is logical weight order. Within each packed byte, the low nibble
is the even logical element and the high nibble is the following odd element.
The producer must normalize any physical device/checkpoint layout first. This
module does not quantize, infer physical layout, or establish hardware/quality
equivalence. OCP MX v1.0 sections 5.3.3 and 5.4.1 define the number formats;
OpenAI's public gpt-oss decoder uses the same E2M1 values.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from .contracts import ContractError, nonempty, object_keys, parse_json

FORMAT = "ocp_mxfp4_e2m1_e8m0"
LAYOUT = "logical_linear_low_nibble_even"
MAX_INPUT_BYTES = 8 * 1024 * 1024
MAX_BLOCKS = 65_536
_HEX16 = re.compile(r"[0-9a-fA-F]{32}\Z")
_HEX1 = re.compile(r"[0-9a-fA-F]{2}\Z")
_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_e2m1(code: int) -> float:
    """Decode one four-bit E2M1 code, retaining the sign of negative zero."""
    if type(code) is not int or not 0 <= code <= 15:
        raise ContractError("E2M1 code must be an integer in [0, 15]")
    magnitude = _MAGNITUDES[code & 7]
    return -magnitude if code & 8 else magnitude


def decode_e8m0(code: int) -> float:
    """Decode a finite E8M0 scale; 0 is 2**-127 and 255 is invalid here."""
    if type(code) is not int or not 0 <= code <= 255:
        raise ContractError("E8M0 code must be an integer in [0, 255]")
    if code == 255:
        raise ContractError("E8M0 scale 0xff is NaN and cannot be compared")
    return 2.0 ** (code - 127)


def unpack_codes(data: bytes) -> tuple[int, ...]:
    """Return 32 logical E2M1 codes from 16 normalized packed bytes."""
    if not isinstance(data, bytes) or len(data) != 16:
        raise ContractError("MXFP4 block data must be exactly 16 bytes")
    return tuple(code for byte in data for code in (byte & 15, byte >> 4))


def decode_block(data: bytes, scale: int) -> tuple[float, ...]:
    """Return 32 logical values. Negative-zero sign is retained by Python."""
    factor = decode_e8m0(scale)
    return tuple(decode_e2m1(code) * factor for code in unpack_codes(data))


def validate_snapshot(value: Any, side: str = "snapshot") -> dict[str, Any]:
    """Validate and normalize one explicit logical-weight JSON snapshot."""
    object_keys(value, {"schema_version", "identity", "expected_policy_version",
                        "policy_version", "format", "layout", "blocks"}, set(), side)
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ContractError(f"{side}.schema_version must be 1")
    identity = value["identity"]
    object_keys(identity, {"logical_shard_id", "weight_id"}, set(), f"{side}.identity")
    for key in ("logical_shard_id", "weight_id"):
        nonempty(identity[key], f"{side}.identity.{key}")
    for key in ("expected_policy_version", "policy_version"):
        nonempty(value[key], f"{side}.{key}")
    if value["format"] != FORMAT:
        raise ContractError(f"{side}.format must be {FORMAT}")
    if value["layout"] != LAYOUT:
        raise ContractError(f"{side}.layout must be {LAYOUT}; normalize physical layout first")
    blocks = value["blocks"]
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= MAX_BLOCKS:
        raise ContractError(f"{side}.blocks must contain 1 to {MAX_BLOCKS} blocks")
    normalized = []
    for index, block in enumerate(blocks):
        where = f"{side}.blocks[{index}]"
        object_keys(block, {"data_hex", "scale_hex"}, set(), where)
        if not isinstance(block["data_hex"], str) or not _HEX16.fullmatch(block["data_hex"]):
            raise ContractError(f"{where}.data_hex must be exactly 32 hex characters")
        if not isinstance(block["scale_hex"], str) or not _HEX1.fullmatch(block["scale_hex"]):
            raise ContractError(f"{where}.scale_hex must be exactly 2 hex characters")
        scale = int(block["scale_hex"], 16)
        if scale == 255:
            raise ContractError(f"{where}.scale_hex: E8M0 0xff is NaN")
        normalized.append((bytes.fromhex(block["data_hex"]), scale))
    return {"identity": dict(identity),
            "expected_policy_version": value["expected_policy_version"],
            "policy_version": value["policy_version"],
            "blocks": normalized}


def compare(expected_value: Any, observed_value: Any) -> dict[str, Any]:
    """Compare stored codes/scales and decoded values at logical positions.

    Numeric +0 and -0 compare equal; their different E2M1 codes still count as
    a storage difference. Likewise scale changes on all-zero blocks cannot pass.
    """
    expected = validate_snapshot(expected_value, "expected")
    observed = validate_snapshot(observed_value, "observed")
    if expected["identity"] != observed["identity"]:
        raise ContractError("expected and observed identity differ")
    if expected["expected_policy_version"] != observed["expected_policy_version"]:
        raise ContractError("expected and observed expected_policy_version differ")
    if len(expected["blocks"]) != len(observed["blocks"]):
        raise ContractError("expected and observed block counts differ")

    stale = [side for side, snapshot in (("expected", expected), ("observed", observed))
             if snapshot["policy_version"] != expected["expected_policy_version"]]
    code_count = scale_count = decoded_count = 0
    first_code = first_scale = first_decoded = None
    for block_index, ((left_data, left_scale), (right_data, right_scale)) in enumerate(
            zip(expected["blocks"], observed["blocks"])):
        if left_scale != right_scale:
            scale_count += 1
            if first_scale is None:
                first_scale = {"block_index": block_index,
                               "expected_scale_hex": f"{left_scale:02x}",
                               "observed_scale_hex": f"{right_scale:02x}"}
        left_codes, right_codes = unpack_codes(left_data), unpack_codes(right_data)
        left_values = decode_block(left_data, left_scale)
        right_values = decode_block(right_data, right_scale)
        for element_index, (left_code, right_code, left, right) in enumerate(
                zip(left_codes, right_codes, left_values, right_values)):
            position = {"block_index": block_index, "element_index": element_index,
                        "global_element_index": block_index * 32 + element_index}
            if left_code != right_code:
                code_count += 1
                if first_code is None:
                    first_code = {**position, "expected_code_hex": f"{left_code:x}",
                                  "observed_code_hex": f"{right_code:x}"}
            if left != right:
                decoded_count += 1
                if first_decoded is None:
                    first_decoded = {**position, "expected_value": left,
                                     "observed_value": right}
    different = bool(stale or code_count or scale_count)
    return {"schema_version": 1, "status": "different" if different else "match",
            "identity": expected["identity"],
            "expected_policy_version": expected["expected_policy_version"],
            "actual_policy_versions": {"expected": expected["policy_version"],
                                       "observed": observed["policy_version"]},
            "stale_policy_sides": stale, "block_count": len(expected["blocks"]),
            "code_difference_count": code_count,
            "scale_difference_count": scale_count,
            "decoded_difference_count": decoded_count,
            "first_code_difference": first_code,
            "first_scale_difference": first_scale,
            "first_decoded_difference": first_decoded,
            "negative_zero_policy": "numeric +0/-0 equal; distinct E2M1 codes differ",
            "evidence_scope": "submitted normalized logical data only; no hardware execution or quality promotion"}


def load_snapshot(path: str | Path) -> dict[str, Any]:
    """Read bounded JSON with the repository's duplicate-key/nonfinite guard."""
    try:
        with Path(path).open("rb") as handle:
            data = handle.read(MAX_INPUT_BYTES + 1)
    except OSError as exc:
        raise ContractError(f"{path}: {exc}") from exc
    if len(data) > MAX_INPUT_BYTES:
        raise ContractError(f"{path}: input exceeds {MAX_INPUT_BYTES} bytes")
    return parse_json(data, str(path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expected", type=Path)
    parser.add_argument("observed", type=Path)
    args = parser.parse_args(argv)
    try:
        result = compare(load_snapshot(args.expected), load_snapshot(args.observed))
    except ContractError as exc:
        print(f"invalid MXFP4 comparison: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "match" else 1


if __name__ == "__main__":
    raise SystemExit(main())
