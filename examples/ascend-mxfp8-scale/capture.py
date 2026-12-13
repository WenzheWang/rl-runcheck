"""Check scale-only stale state across two native Ascend MXFP8 linear reloads."""

import hashlib
import json
from pathlib import Path

import torch
import torch_npu
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod


def digest(tensor):
    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def packed(value):
    quantized, scale = torch_npu.npu_dynamic_mx_quant(value, dst_type=torch.float8_e4m3fn)
    return quantized, scale.view(torch.uint8).reshape(value.shape[0], value.shape[1] // 32)


def make_layer(weight, scale):
    layer = torch.nn.Module()
    layer.skip_weight_nz_conversion = True
    layer.register_parameter("weight", torch.nn.Parameter(weight.clone(), requires_grad=False))
    layer.register_parameter("weight_scale", torch.nn.Parameter(scale.clone(), requires_grad=False))
    return layer


def main():
    count = torch.npu.device_count()
    print(f"Visible NPUs: {count}", flush=True)
    if count != 1:
        raise RuntimeError("The canary requires exactly one visible NPU")
    torch.npu.set_device(0)
    n_rows, in_size, out_size = 16, 256, 128
    ref_x = ((torch.arange(n_rows * in_size).reshape(n_rows, in_size) % 5) + 1).float()
    ref_w = ((torch.arange(out_size * in_size).reshape(out_size, in_size) % 7) + 1).float()
    x = ref_x.to("npu:0", torch.bfloat16)
    weight = ref_w.to("npu:0", torch.bfloat16)
    x_quant, x_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    method = object.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    method.group_size = 32

    def output(layer):
        values = method.apply(layer, (x_quant, x_scale))
        torch.npu.synchronize()
        return values.cpu()

    quant, scale = packed(weight)
    live = make_layer(quant, scale)
    method.process_weights_after_loading(live)
    cached_ptr = (live.weight.data_ptr(), live.weight_scale.data_ptr())
    previous = output(live)
    assert torch.equal(previous, (ref_x @ ref_w.T).to(torch.bfloat16)), "initial output differs from analytical baseline"
    updates = []
    for factor in (2, 4):
        previous_scale = live.weight_scale.detach().clone()
        old_value = digest(live.weight)
        next_quant, next_scale = packed(weight * factor)
        cold = make_layer(next_quant, next_scale)
        method.process_weights_after_loading(cold)
        expected = output(cold)
        reference = ((ref_x @ ref_w.T) * factor).to(torch.bfloat16)
        assert torch.equal(expected, reference)
        method.restore_weights_for_rl_loading(live)
        live.weight.data.copy_(next_quant)
        live.weight_scale.data.copy_(next_scale)
        method.process_weights_after_loading(live)
        assert (live.weight.data_ptr(), live.weight_scale.data_ptr()) == cached_ptr
        assert digest(live.weight) == old_value == digest(cold.weight)
        assert digest(live.weight_scale) == digest(cold.weight_scale) != digest(previous_scale)
        healthy = output(live)
        assert torch.equal(healthy, expected)
        live.weight_scale.data.copy_(previous_scale)
        observed_stale_scale = digest(live.weight_scale)
        stale = output(live)
        assert torch.equal(stale, previous) and not torch.equal(stale, expected)
        method.restore_weights_for_rl_loading(live)
        live.weight.data.copy_(next_quant)
        live.weight_scale.data.copy_(next_scale)
        method.process_weights_after_loading(live)
        repaired = output(live)
        assert torch.equal(repaired, expected)
        updates.append({
            "factor": factor,
            "value_bytes_match": digest(live.weight) == digest(cold.weight),
            "stale_scale_matches_expected": observed_stale_scale == digest(cold.weight_scale),
            "repaired_scale_matches_expected": digest(live.weight_scale) == digest(cold.weight_scale),
            "healthy_equals_cold": torch.equal(healthy, expected),
            "stale_equals_previous": torch.equal(stale, previous),
            "repair_equals_cold": torch.equal(repaired, expected),
            "stale_max_abs_delta": float((stale.float() - expected.float()).abs().max()),
            "stale_max_relative_delta": float(((stale.float() - expected.float()).abs() / expected.float().abs()).max()),
        })
        previous = expected
    result = {
        "status": "passed", "scope": "one native linear component, two updates",
        "torch": torch.__version__, "torch_npu": torch_npu.__version__,
        "shape_mkn": [n_rows, in_size, out_size], "output_elements": n_rows * out_size,
        "operand_dtype": str(quant.dtype), "scale_group": 32, "updates": updates,
    }
    Path("mxfp8-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
