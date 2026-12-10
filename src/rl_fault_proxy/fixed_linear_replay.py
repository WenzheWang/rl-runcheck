"""Collect schema 2 controls from two fixed-shape PyTorch linear calls."""
from __future__ import annotations

import math

from .contracts import ContractError, nonempty
from .layer_trace import PAIRS


def replay_linear_positions(*, pair, stage, changed_variable, rows, left_input, right_input,
                            project_left, project_right, observed_left, observed_right, column_start=0):
    """Run each supplied projection once on its full operand and measure its original row slots.

    Each row is (response_position, left_slot, right_slot). Observed outputs are
    snapshots in that order over the same contiguous, rank-local column slice.
    Callers determine the native kernel, weights and execution context. The
    callbacks must leave the supplied inputs and observed outputs unchanged.
    """
    import torch

    if pair not in PAIRS:
        raise ContractError("pair: expected a supported comparison")
    nonempty(stage, "stage")
    nonempty(changed_variable, "changed_variable")
    try:
        rows = list(rows)
    except TypeError as exc:
        raise ContractError("rows: expected position and physical row triples") from exc
    if not rows or any(not isinstance(row, (tuple, list)) or len(row) != 3 or
                       any(type(i) is not int or i < 0 for i in row) for row in rows):
        raise ContractError("rows: expected nonnegative (position, left_slot, right_slot) triples")
    positions, left_slots, right_slots = zip(*rows)
    if any(len(set(indices)) != len(rows) for indices in (positions, left_slots, right_slots)):
        raise ContractError("repeated position or physical row slot in a single call")
    if type(column_start) is not int or column_start < 0:
        raise ContractError("column_start: expected a nonnegative integer")
    operands = (left_input, right_input, observed_left, observed_right)
    if any(not isinstance(x, torch.Tensor) or x.layout != torch.strided or
           x.ndim != 2 or not x.is_floating_point() for x in operands):
        raise ContractError("inputs and observed outputs must be dense floating point matrices")
    if (left_input.device != right_input.device or not left_input.shape[1] or left_input.shape[1] != right_input.shape[1]
            or max(left_slots) >= left_input.shape[0] or max(right_slots) >= right_input.shape[0]):
        raise ContractError("physical row slots or input matrices do not match the two fixed calls")
    if observed_left.shape != observed_right.shape or observed_left.shape[0] != len(rows) or not observed_left.shape[1]:
        raise ContractError("observed outputs must contain the same columns and one row per position")
    if not callable(project_left) or not callable(project_right):
        raise ContractError("both fixed calls must be callable")

    device = left_input.device
    left_index = torch.tensor(left_slots, device=device, dtype=torch.long)
    right_index = torch.tensor(right_slots, device=device, dtype=torch.long)
    width = observed_left.shape[1]

    def version(operand):
        try:
            return operand._version
        except RuntimeError:
            # Tensors created in inference mode have no version counter.
            return None

    versions = tuple(version(operand) for operand in operands)
    indices = (left_index, right_index, None, None)
    snapshots = tuple(
        (operand.detach().index_select(0, index) if index is not None else operand.detach().clone())
        if before is None else None
        for operand, before, index in zip(operands, versions, indices)
    )

    def inputs_unchanged():
        for operand, before, index, snapshot in zip(operands, versions, indices, snapshots):
            if before is not None:
                if version(operand) != before:
                    return False
            elif not torch.equal(
                operand.detach().index_select(0, index) if index is not None else operand,
                snapshot,
            ):
                return False
        return True

    # Measure the caller's original inputs before either projection can change
    # them. Keep only one scalar per selected row, even for wide operands.
    chunk = max(1, (1 << 20) // max(left_input.shape[1], width))
    input_dtype = torch.float64 if any(x.dtype == torch.float64 for x in operands) else torch.float32
    shared_inputs = []
    for start in range(0, len(rows), chunk):
        section = slice(start, start + chunk)
        x = left_input.detach().index_select(0, left_index[section])
        y = right_input.detach().index_select(0, right_index[section])
        shared_inputs.append((x.to(input_dtype) - y.to(input_dtype)).abs().amax(dim=1))
    shared_inputs = torch.cat(shared_inputs)

    def project(get_output, operand, index):
        output = get_output(operand)
        if not inputs_unchanged():
            raise ContractError("projection modified an input or observed output in place")
        if (not isinstance(output, torch.Tensor) or output.layout != torch.strided or
                output.ndim != 2 or not output.is_floating_point()
                or output.device != device or output.shape[0] != operand.shape[0]
                or output.shape[1] < column_start + width):
            raise ContractError("projection output must retain all original rows and the requested columns")
        return output.detach().narrow(1, column_start, width).index_select(0, index)

    # Release the full left logits before running the right call. Only selected
    # rows and columns are kept. Neither forward receives a sliced or repacked input.
    left = project(project_left, left_input, left_index)
    right = project(project_right, right_input, right_index)
    dtype = torch.float64 if any(x.dtype == torch.float64 for x in (*operands, left, right)) else torch.float32

    def difference(a, b):
        return (a.detach().to(device=device, dtype=dtype) - b.detach().to(device=device, dtype=dtype)).abs().amax(dim=1)

    # Bound temporary expanded measurements for a large vocabulary.
    metrics = []
    for start in range(0, len(rows), chunk):
        section = slice(start, start + chunk)
        observed_a, observed_b = observed_left[section], observed_right[section]
        replay_a, replay_b = left[section], right[section]
        metrics.append(torch.stack([shared_inputs[section].to(dtype), difference(observed_a, observed_b), difference(replay_a, replay_b),
                                    difference(replay_a, observed_a), difference(replay_b, observed_b)], dim=1))
    records = []
    left_name, right_name = pair.split("_")
    for pos, values in zip(positions, torch.cat(metrics).cpu().tolist()):
        if not all(math.isfinite(value) for value in values):
            raise ContractError("fixed replay produced a nonfinite measurement")
        shared, observed, replayed, lres, rres = values
        records.append({"pair": pair, "stage": stage, "position": pos, "changed_variable": changed_variable,
                        "shared_input_max_abs": shared, "observed_output_max_abs": observed,
                        "replayed_output_max_abs": replayed, "replay_residuals": {left_name: lres, right_name: rres}})
    return records
